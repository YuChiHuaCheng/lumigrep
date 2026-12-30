use crate::index::{
    StoredVector, default_index_path, get_or_compute_text_embedding, index_directory,
    load_all_vectors, open_index_db,
};
use crate::media::{load_image, preprocess_image};
use crate::model::InferenceEngine;
use anyhow::{Context, Result, bail};
use serde::Serialize;
use std::collections::HashSet;
use std::path::PathBuf;

pub const MAX_REFERENCE_IMAGES: usize = 8;

#[derive(Debug, Clone)]
pub struct SearchRequest {
    pub dir: PathBuf,
    pub index_path: Option<PathBuf>,
    pub query: Option<String>,
    pub images: Vec<PathBuf>,
    pub top: usize,
    pub threshold: Option<f32>,
    pub no_index: bool,
    pub reindex: bool,
    pub subset_paths: Option<HashSet<PathBuf>>,
}

#[derive(Debug, Clone, Serialize)]
pub struct SearchHit {
    pub path: String,
    pub rel_path: String,
    pub score: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text_score: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub image_score: Option<f32>,
}

#[derive(Debug, Clone, Serialize)]
pub struct SearchResponse {
    pub hits: Vec<SearchHit>,
    pub total_candidates: usize,
    pub closest_miss: Option<SearchHit>,
    pub query_cached: bool,
    pub elapsed_ms: u64,
}

#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (x, y) in a.iter().zip(b.iter()) {
        sum += x * y;
    }
    sum
}

/// Robust z-score `(x - median) / (1.4826 * MAD)` for combining text and image similarity scales.
pub fn robust_z_scores(values: &[f32]) -> Vec<f32> {
    if values.is_empty() {
        return Vec::new();
    }
    let median = compute_median(values);
    let abs_devs: Vec<f32> = values.iter().map(|v| (v - median).abs()).collect();
    let mad = compute_median(&abs_devs);
    let scale = 1.4826 * mad;
    if scale <= 1e-6 {
        return vec![0.0; values.len()];
    }
    values.iter().map(|v| (v - median) / scale).collect()
}

fn compute_median(values: &[f32]) -> f32 {
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let n = sorted.len();
    if n % 2 == 1 {
        sorted[n / 2]
    } else {
        0.5 * (sorted[n / 2 - 1] + sorted[n / 2])
    }
}

pub fn run_search<F>(
    engine: &mut InferenceEngine,
    req: &SearchRequest,
    on_progress: F,
) -> Result<SearchResponse>
where
    F: FnMut(usize, usize),
{
    let t0 = std::time::Instant::now();
    let has_text = req
        .query
        .as_deref()
        .map(|s| !s.trim().is_empty())
        .unwrap_or(false);
    let has_images = !req.images.is_empty();
    if !has_text && !has_images {
        bail!("provide a text query, at least one --image reference, or both");
    }
    if req.images.len() > MAX_REFERENCE_IMAGES {
        bail!(
            "at most {} reference images are supported (got {})",
            MAX_REFERENCE_IMAGES,
            req.images.len()
        );
    }

    let canonical_root = std::fs::canonicalize(&req.dir)
        .with_context(|| format!("directory not found: {}", req.dir.display()))?;
    let db_path = req
        .index_path
        .clone()
        .unwrap_or_else(|| default_index_path(&canonical_root));

    if !req.no_index || req.reindex || !db_path.is_file() {
        index_directory(
            engine,
            &canonical_root,
            Some(&db_path),
            req.reindex,
            on_progress,
        )?;
    }

    let model_name = engine.model.manifest.name.clone();
    let embed_dim = engine.model.manifest.embed_dim;
    let conn = open_index_db(&db_path, &model_name, embed_dim)?;

    // Resolve reference image canonical paths so we exclude exact reference files from results
    let mut ref_canon: HashSet<PathBuf> = HashSet::new();
    let mut ref_vecs: Vec<Vec<f32>> = Vec::new();
    if has_images {
        let mut ref_tensors = Vec::with_capacity(req.images.len());
        let manifest = engine.model.manifest.clone();
        for img_path in &req.images {
            let canon = std::fs::canonicalize(img_path)
                .with_context(|| format!("reference image not found: {}", img_path.display()))?;
            if ref_canon.insert(canon.clone()) {
                let img = load_image(&canon)?;
                ref_tensors.push(preprocess_image(&img, &manifest)?);
            }
        }
        ref_vecs = engine.embed_images(&ref_tensors)?;
    }

    let mut query_cached = false;
    let text_vec = if has_text {
        let q = req.query.as_deref().unwrap().trim();
        let (v, cached) = get_or_compute_text_embedding(Some(&conn), engine, q)?;
        query_cached = cached;
        Some(v)
    } else {
        None
    };

    let all_vecs = load_all_vectors(&conn, &canonical_root, embed_dim)?;
    let candidates: Vec<&StoredVector> = all_vecs
        .iter()
        .filter(|v| {
            if ref_canon.contains(&v.abs_path) {
                return false;
            }
            if let Some(subset) = &req.subset_paths {
                return subset.contains(&v.abs_path);
            }
            true
        })
        .collect();

    let total_candidates = candidates.len();
    if total_candidates == 0 {
        return Ok(SearchResponse {
            hits: Vec::new(),
            total_candidates: 0,
            closest_miss: None,
            query_cached,
            elapsed_ms: t0.elapsed().as_millis() as u64,
        });
    }

    let text_thresh = req
        .threshold
        .unwrap_or(engine.model.manifest.default_text_threshold);
    let img_thresh = req
        .threshold
        .unwrap_or(engine.model.manifest.default_image_threshold);
    let disable_threshold = req.threshold.map(|t| t < 0.0).unwrap_or(false);

    // Compute raw scores
    let text_scores: Vec<f32> = if let Some(ref tv) = text_vec {
        candidates.iter().map(|c| dot(&c.vec, tv)).collect()
    } else {
        Vec::new()
    };

    let (img_means, img_bests): (Vec<f32>, Vec<f32>) = if !ref_vecs.is_empty() {
        let mut means = Vec::with_capacity(total_candidates);
        let mut bests = Vec::with_capacity(total_candidates);
        for c in &candidates {
            let mut sum = 0.0f32;
            let mut best = f32::NEG_INFINITY;
            for rv in &ref_vecs {
                let s = dot(&c.vec, rv);
                sum += s;
                if s > best {
                    best = s;
                }
            }
            means.push(sum / (ref_vecs.len() as f32));
            bests.push(best);
        }
        (means, bests)
    } else {
        (Vec::new(), Vec::new())
    };

    let combined_scores: Vec<f32> = match (has_text, has_images) {
        (true, false) => text_scores.clone(),
        (false, true) => img_means.clone(),
        (true, true) => {
            let tz = robust_z_scores(&text_scores);
            let iz = robust_z_scores(&img_means);
            tz.into_iter().zip(iz).map(|(a, b)| a + b).collect()
        }
        (false, false) => unreachable!(),
    };

    let mut passed: Vec<SearchHit> = Vec::new();
    let mut best_overall: Option<SearchHit> = None;

    for i in 0..total_candidates {
        let c = candidates[i];
        let score = combined_scores[i];
        let t_s = if has_text { Some(text_scores[i]) } else { None };
        let i_s = if has_images { Some(img_bests[i]) } else { None };

        let ok = if disable_threshold {
            true
        } else {
            let t_ok = !has_text || text_scores[i] >= text_thresh;
            let i_ok = !has_images || img_bests[i] >= img_thresh;
            t_ok && i_ok
        };

        let hit = SearchHit {
            path: c.abs_path.to_string_lossy().to_string(),
            rel_path: c.rel_path.clone(),
            score,
            text_score: if has_text && has_images { t_s } else { None },
            image_score: if has_images && (has_text || ref_vecs.len() > 1) {
                i_s
            } else {
                None
            },
        };

        let better_than_best = match &best_overall {
            None => true,
            Some(b) => hit.score > b.score || (hit.score == b.score && hit.rel_path < b.rel_path),
        };
        if better_than_best {
            best_overall = Some(hit.clone());
        }

        if ok {
            passed.push(hit);
        }
    }

    // Deterministic sort: score descending, rel_path ascending
    passed.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.rel_path.cmp(&b.rel_path))
    });
    passed.truncate(req.top);

    let closest_miss = if passed.is_empty() {
        best_overall
    } else {
        None
    };

    Ok(SearchResponse {
        hits: passed,
        total_candidates,
        closest_miss,
        query_cached,
        elapsed_ms: t0.elapsed().as_millis() as u64,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn robust_z_scores_handles_constant_and_outliers() {
        let constant = robust_z_scores(&[0.5, 0.5, 0.5]);
        assert_eq!(constant, vec![0.0, 0.0, 0.0]);

        let vals = vec![0.1, 0.2, 0.22, 0.25, 0.9];
        let z = robust_z_scores(&vals);
        assert!(z[4] > z[3] && z[3] > z[0]);
        assert!((z[2] - 0.0).abs() < 1e-5);
    }
}
