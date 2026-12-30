use crate::index::{
    StoredVector, default_index_path, get_or_compute_text_embedding, index_directory,
    index_ocr_only, load_all_ocr_texts, load_all_vectors, open_db_base, open_index_db,
};
use crate::media::{load_image, preprocess_image};
use crate::model::InferenceEngine;
use crate::ocr::score_ocr_match;
use anyhow::{Context, Result, bail};
use serde::Serialize;
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;

pub const MAX_REFERENCE_IMAGES: usize = 8;
const OCR_BOOST_WEIGHT: f32 = 0.55;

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
    pub use_ocr: bool,
    pub ocr_only: bool,
    pub fast_ocr: bool,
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
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ocr_score: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ocr_snippet: Option<String>,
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

/// Pure local OCR search without loading any CLIP vision or text model.
pub fn run_ocr_only_search<F>(req: &SearchRequest, on_progress: F) -> Result<SearchResponse>
where
    F: FnMut(&str, usize, usize),
{
    let t0 = std::time::Instant::now();
    let Some(query) = req
        .query
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    else {
        bail!("--ocr-only requires a text query");
    };

    let canonical_root = std::fs::canonicalize(&req.dir)
        .with_context(|| format!("directory not found: {}", req.dir.display()))?;
    let db_path = req
        .index_path
        .clone()
        .unwrap_or_else(|| default_index_path(&canonical_root));

    if !req.no_index || req.reindex || !db_path.is_file() {
        index_ocr_only(
            &canonical_root,
            Some(&db_path),
            req.reindex,
            req.fast_ocr,
            on_progress,
        )?;
    }

    let conn = open_db_base(&db_path)?;
    let ocr_map = load_all_ocr_texts(&conn)?;
    let total_candidates = ocr_map.len();

    let min_thresh = req.threshold.unwrap_or(0.45);
    let disable_threshold = req.threshold.map(|t| t < 0.0).unwrap_or(false);

    let mut passed: Vec<SearchHit> = Vec::new();
    let mut best_overall: Option<SearchHit> = None;

    for (rel_path, txt) in &ocr_map {
        let abs_path = canonical_root.join(rel_path);
        if let Some(subset) = &req.subset_paths {
            if !subset.contains(&abs_path) {
                continue;
            }
        }
        let (ocr_score, snippet) = score_ocr_match(query, txt);
        if ocr_score <= 0.0 && !disable_threshold {
            continue;
        }
        let hit = SearchHit {
            path: abs_path.to_string_lossy().to_string(),
            rel_path: rel_path.clone(),
            score: ocr_score,
            text_score: None,
            image_score: None,
            ocr_score: Some(ocr_score),
            ocr_snippet: snippet,
        };
        if best_overall
            .as_ref()
            .map(|b| hit.score > b.score)
            .unwrap_or(true)
        {
            best_overall = Some(hit.clone());
        }
        if disable_threshold || ocr_score >= min_thresh {
            passed.push(hit);
        }
    }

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
        query_cached: false,
        elapsed_ms: t0.elapsed().as_millis() as u64,
    })
}

pub fn run_search<F>(
    engine: &mut InferenceEngine,
    req: &SearchRequest,
    on_progress: F,
) -> Result<SearchResponse>
where
    F: FnMut(&str, usize, usize),
{
    if req.ocr_only {
        return run_ocr_only_search(req, on_progress);
    }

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
            req.use_ocr && has_text,
            req.fast_ocr,
            on_progress,
        )?;
    }

    let model_name = engine.model.manifest.name.clone();
    let embed_dim = engine.model.manifest.embed_dim;
    let conn = open_index_db(&db_path, &model_name, embed_dim)?;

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
    let ocr_map: HashMap<String, String> = if req.use_ocr && has_text {
        load_all_ocr_texts(&conn)?
    } else {
        HashMap::new()
    };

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

    let base_scores: Vec<f32> = match (has_text, has_images) {
        (true, false) => text_scores.clone(),
        (false, true) => img_means.clone(),
        (true, true) => {
            let tz = robust_z_scores(&text_scores);
            let iz = robust_z_scores(&img_means);
            tz.into_iter().zip(iz).map(|(a, b)| a + b).collect()
        }
        (false, false) => unreachable!(),
    };

    let q_str = req.query.as_deref().unwrap_or("").trim();
    let mut passed: Vec<SearchHit> = Vec::new();
    let mut best_overall: Option<SearchHit> = None;

    for i in 0..total_candidates {
        let c = candidates[i];
        let (ocr_s, ocr_snip) = if req.use_ocr && has_text {
            if let Some(doc_txt) = ocr_map.get(&c.rel_path) {
                score_ocr_match(q_str, doc_txt)
            } else {
                (0.0, None)
            }
        } else {
            (0.0, None)
        };

        let score = if ocr_s > 0.0 {
            base_scores[i] + OCR_BOOST_WEIGHT * ocr_s
        } else {
            base_scores[i]
        };

        let t_s = if has_text { Some(text_scores[i]) } else { None };
        let i_s = if has_images { Some(img_bests[i]) } else { None };

        let ok = if disable_threshold {
            true
        } else if ocr_s >= 0.50 && !has_images {
            true
        } else {
            let t_ok = !has_text || text_scores[i] >= text_thresh || ocr_s >= 0.50;
            let i_ok = !has_images || img_bests[i] >= img_thresh;
            t_ok && i_ok
        };

        let hit = SearchHit {
            path: c.abs_path.to_string_lossy().to_string(),
            rel_path: c.rel_path.clone(),
            score,
            text_score: if (has_text && has_images) || (req.use_ocr && ocr_s > 0.0) {
                t_s
            } else {
                None
            },
            image_score: if has_images && (has_text || ref_vecs.len() > 1) {
                i_s
            } else {
                None
            },
            ocr_score: if ocr_s > 0.0 { Some(ocr_s) } else { None },
            ocr_snippet: ocr_snip,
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
