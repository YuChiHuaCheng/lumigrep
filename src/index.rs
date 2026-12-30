use crate::media::{DiscoveredFile, discover_images, load_image, preprocess_image};
use crate::model::InferenceEngine;
use crate::ocr::extract_ocr_text;
use anyhow::{Context, Result};
use half::f16;
use rayon::prelude::*;
use rusqlite::{Connection, params};
use serde::Serialize;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

const SCHEMA_VERSION: &str = "2";
const INFER_BATCH_SIZE: usize = 8;
const COMMIT_CHUNK_SIZE: usize = 64;
const OCR_CHUNK_SIZE: usize = 32;

#[derive(Debug, Clone, Serialize)]
pub struct IndexStats {
    pub total_files: usize,
    pub indexed: usize,
    pub skipped_cached: usize,
    pub skipped_failed: usize,
    pub removed_stale: usize,
    pub ocr_indexed: usize,
    pub ocr_cached: usize,
    pub elapsed_ms: u64,
    pub index_path: String,
    pub model_name: String,
}

#[derive(Debug, Clone)]
pub struct StoredVector {
    pub rel_path: String,
    pub abs_path: PathBuf,
    pub vec: Vec<f32>,
}

pub fn default_index_path(root: &Path) -> PathBuf {
    root.join(".lumigrep.db")
}

pub fn encode_f16_le(vec: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(vec.len() * 2);
    for &x in vec {
        bytes.extend_from_slice(&f16::from_f32(x).to_le_bytes());
    }
    bytes
}

pub fn decode_f16_le(bytes: &[u8]) -> Vec<f32> {
    let n = bytes.len() / 2;
    let mut out = Vec::with_capacity(n);
    for chunk in bytes.chunks_exact(2) {
        out.push(f16::from_le_bytes([chunk[0], chunk[1]]).to_f32());
    }
    out
}

pub fn open_db_base(db_path: &Path) -> Result<Connection> {
    if let Some(parent) = db_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("failed creating parent dir {}", parent.display()))?;
        }
    }
    let conn = Connection::open(db_path)
        .with_context(|| format!("failed opening sqlite index {}", db_path.display()))?;
    conn.pragma_update(None, "journal_mode", "WAL")?;
    conn.pragma_update(None, "synchronous", "NORMAL")?;
    conn.busy_timeout(std::time::Duration::from_secs(30))?;

    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS meta (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS images (
            rel_path TEXT PRIMARY KEY,
            file_size INTEGER NOT NULL,
            mtime_ns INTEGER NOT NULL,
            embedding BLOB NOT NULL
        );
        CREATE TABLE IF NOT EXISTS query_cache (
            query_text TEXT PRIMARY KEY,
            embedding BLOB NOT NULL
        );
        CREATE TABLE IF NOT EXISTS failed_files (
            rel_path TEXT PRIMARY KEY,
            file_size INTEGER NOT NULL,
            mtime_ns INTEGER NOT NULL
        );
        CREATE TABLE IF NOT EXISTS ocr_texts (
            rel_path TEXT PRIMARY KEY,
            file_size INTEGER NOT NULL,
            mtime_ns INTEGER NOT NULL,
            text TEXT NOT NULL
        );",
    )?;
    Ok(conn)
}

pub fn open_index_db(db_path: &Path, model_name: &str, embed_dim: usize) -> Result<Connection> {
    let conn = open_db_base(db_path)?;

    let existing_model: Option<String> = conn
        .query_row("SELECT value FROM meta WHERE key = 'model_name'", [], |r| {
            r.get(0)
        })
        .ok();
    let existing_dim: Option<String> = conn
        .query_row("SELECT value FROM meta WHERE key = 'embed_dim'", [], |r| {
            r.get(0)
        })
        .ok();

    if existing_model.as_deref() != Some(model_name)
        || existing_dim.as_deref() != Some(&embed_dim.to_string())
    {
        // Note: switching CLIP models invalidates image/query embeddings,
        // while preserving model-independent `ocr_texts`!
        conn.execute("DELETE FROM images", [])?;
        conn.execute("DELETE FROM query_cache", [])?;
        conn.execute("DELETE FROM failed_files", [])?;
        conn.execute(
            "INSERT OR REPLACE INTO meta (key, value) VALUES ('schema_version', ?1)",
            params![SCHEMA_VERSION],
        )?;
        conn.execute(
            "INSERT OR REPLACE INTO meta (key, value) VALUES ('model_name', ?1)",
            params![model_name],
        )?;
        conn.execute(
            "INSERT OR REPLACE INTO meta (key, value) VALUES ('embed_dim', ?1)",
            params![embed_dim.to_string()],
        )?;
    }

    Ok(conn)
}

pub fn index_directory<F>(
    engine: &mut InferenceEngine,
    root: &Path,
    index_path: Option<&Path>,
    reindex: bool,
    with_ocr: bool,
    fast_ocr: bool,
    mut on_progress: F,
) -> Result<IndexStats>
where
    F: FnMut(&str, usize, usize),
{
    let t0 = std::time::Instant::now();
    let canonical_root = std::fs::canonicalize(root)
        .with_context(|| format!("directory not found: {}", root.display()))?;
    let db_path = index_path
        .map(PathBuf::from)
        .unwrap_or_else(|| default_index_path(&canonical_root));

    let model_name = engine.model.manifest.name.clone();
    let embed_dim = engine.model.manifest.embed_dim;
    let mut conn = open_index_db(&db_path, &model_name, embed_dim)?;

    if reindex {
        conn.execute("DELETE FROM images", [])?;
        conn.execute("DELETE FROM failed_files", [])?;
        if with_ocr {
            conn.execute("DELETE FROM ocr_texts", [])?;
        }
    }

    let discovered = discover_images(&canonical_root)?;
    let total_files = discovered.len();

    let mut existing: HashMap<String, (u64, i64)> = HashMap::new();
    {
        let mut stmt = conn.prepare("SELECT rel_path, file_size, mtime_ns FROM images")?;
        let rows = stmt.query_map([], |row| {
            Ok((
                row.get::<_, String>(0)?,
                row.get::<_, i64>(1)? as u64,
                row.get::<_, i64>(2)?,
            ))
        })?;
        for r in rows.flatten() {
            existing.insert(r.0, (r.1, r.2));
        }
    }

    let mut known_failed: HashMap<String, (u64, i64)> = HashMap::new();
    {
        let mut stmt = conn.prepare("SELECT rel_path, file_size, mtime_ns FROM failed_files")?;
        let rows = stmt.query_map([], |row| {
            Ok((
                row.get::<_, String>(0)?,
                row.get::<_, i64>(1)? as u64,
                row.get::<_, i64>(2)?,
            ))
        })?;
        for r in rows.flatten() {
            known_failed.insert(r.0, (r.1, r.2));
        }
    }

    let discovered_set: HashSet<&str> = discovered.iter().map(|f| f.rel_path.as_str()).collect();
    let stale: Vec<String> = existing
        .keys()
        .filter(|k| !discovered_set.contains(k.as_str()))
        .cloned()
        .collect();
    let removed_stale = stale.len();
    if !stale.is_empty() {
        let tx = conn.transaction()?;
        {
            let mut del = tx.prepare("DELETE FROM images WHERE rel_path = ?1")?;
            let mut del_ocr = tx.prepare("DELETE FROM ocr_texts WHERE rel_path = ?1")?;
            for s in &stale {
                del.execute(params![s])?;
                del_ocr.execute(params![s])?;
            }
        }
        tx.commit()?;
    }

    let mut to_index: Vec<&DiscoveredFile> = Vec::new();
    let mut skipped_cached = 0usize;
    let mut skipped_failed = 0usize;
    for f in &discovered {
        if let Some(&(sz, mt)) = existing.get(&f.rel_path) {
            if sz == f.size && mt == f.mtime_ns {
                skipped_cached += 1;
                continue;
            }
        }
        if let Some(&(sz, mt)) = known_failed.get(&f.rel_path) {
            if sz == f.size && mt == f.mtime_ns {
                skipped_failed += 1;
                continue;
            }
        }
        to_index.push(f);
    }

    let mut indexed = 0usize;
    let manifest = engine.model.manifest.clone();

    if !to_index.is_empty() {
        let mut done_so_far = skipped_cached + skipped_failed;
        on_progress("embed", done_so_far, total_files);

        for chunk in to_index.chunks(COMMIT_CHUNK_SIZE) {
            let decoded: Vec<(&DiscoveredFile, Option<Vec<f32>>)> = chunk
                .par_iter()
                .map(|&f| {
                    let tensor = load_image(&f.abs_path)
                        .and_then(|img| preprocess_image(&img, &manifest))
                        .ok();
                    (f, tensor)
                })
                .collect();

            let mut valid_files: Vec<&DiscoveredFile> = Vec::new();
            let mut valid_tensors: Vec<Vec<f32>> = Vec::new();
            let mut newly_failed: Vec<&DiscoveredFile> = Vec::new();
            for (f, maybe_t) in decoded {
                if let Some(t) = maybe_t {
                    valid_files.push(f);
                    valid_tensors.push(t);
                } else {
                    skipped_failed += 1;
                    newly_failed.push(f);
                }
            }

            if !newly_failed.is_empty() {
                let tx = conn.transaction()?;
                {
                    let mut ins_fail = tx.prepare(
                        "INSERT OR REPLACE INTO failed_files (rel_path, file_size, mtime_ns)
                         VALUES (?1, ?2, ?3)",
                    )?;
                    for f in &newly_failed {
                        ins_fail.execute(params![f.rel_path, f.size as i64, f.mtime_ns])?;
                    }
                }
                tx.commit()?;
            }

            let mut pairs: Vec<(&DiscoveredFile, Vec<u8>)> = Vec::with_capacity(valid_files.len());
            if !valid_files.is_empty() {
                engine.ensure_vision()?;
                for (f_batch, t_batch) in valid_files
                    .chunks(INFER_BATCH_SIZE)
                    .zip(valid_tensors.chunks(INFER_BATCH_SIZE))
                {
                    let vecs = engine.embed_images(t_batch)?;
                    for (f, v) in f_batch.iter().zip(vecs.iter()) {
                        pairs.push((*f, encode_f16_le(v)));
                    }
                }
            }

            if !pairs.is_empty() {
                let tx = conn.transaction()?;
                {
                    let mut ins = tx.prepare(
                        "INSERT OR REPLACE INTO images (rel_path, file_size, mtime_ns, embedding)
                         VALUES (?1, ?2, ?3, ?4)",
                    )?;
                    for (f, blob) in &pairs {
                        ins.execute(params![f.rel_path, f.size as i64, f.mtime_ns, blob])?;
                    }
                }
                tx.commit()?;
                indexed += pairs.len();
            }

            done_so_far += chunk.len();
            on_progress("embed", done_so_far, total_files);
        }
    }

    let (ocr_indexed, ocr_cached) = if with_ocr {
        index_ocr_conn(&mut conn, &discovered, false, fast_ocr, &mut on_progress)?
    } else {
        (0, 0)
    };

    Ok(IndexStats {
        total_files,
        indexed,
        skipped_cached,
        skipped_failed,
        removed_stale,
        ocr_indexed,
        ocr_cached,
        elapsed_ms: t0.elapsed().as_millis() as u64,
        index_path: db_path.to_string_lossy().to_string(),
        model_name,
    })
}

/// Incrementally extract local OCR text without requiring any CLIP model to be loaded.
pub fn index_ocr_only<F>(
    root: &Path,
    index_path: Option<&Path>,
    reindex: bool,
    fast_ocr: bool,
    mut on_progress: F,
) -> Result<(usize, usize, usize)>
where
    F: FnMut(&str, usize, usize),
{
    let canonical_root = std::fs::canonicalize(root)
        .with_context(|| format!("directory not found: {}", root.display()))?;
    let db_path = index_path
        .map(PathBuf::from)
        .unwrap_or_else(|| default_index_path(&canonical_root));
    let mut conn = open_db_base(&db_path)?;
    let discovered = discover_images(&canonical_root)?;
    let (ocr_indexed, ocr_cached) =
        index_ocr_conn(&mut conn, &discovered, reindex, fast_ocr, &mut on_progress)?;
    Ok((discovered.len(), ocr_indexed, ocr_cached))
}

fn index_ocr_conn<F>(
    conn: &mut Connection,
    discovered: &[DiscoveredFile],
    reindex: bool,
    fast_ocr: bool,
    on_progress: &mut F,
) -> Result<(usize, usize)>
where
    F: FnMut(&str, usize, usize),
{
    if reindex {
        conn.execute("DELETE FROM ocr_texts", [])?;
    }

    let mut existing: HashMap<String, (u64, i64)> = HashMap::new();
    {
        let mut stmt = conn.prepare("SELECT rel_path, file_size, mtime_ns FROM ocr_texts")?;
        let rows = stmt.query_map([], |row| {
            Ok((
                row.get::<_, String>(0)?,
                row.get::<_, i64>(1)? as u64,
                row.get::<_, i64>(2)?,
            ))
        })?;
        for r in rows.flatten() {
            existing.insert(r.0, (r.1, r.2));
        }
    }

    let discovered_set: HashSet<&str> = discovered.iter().map(|f| f.rel_path.as_str()).collect();
    let stale: Vec<String> = existing
        .keys()
        .filter(|k| !discovered_set.contains(k.as_str()))
        .cloned()
        .collect();
    if !stale.is_empty() {
        let tx = conn.transaction()?;
        {
            let mut del = tx.prepare("DELETE FROM ocr_texts WHERE rel_path = ?1")?;
            for s in &stale {
                del.execute(params![s])?;
            }
        }
        tx.commit()?;
    }

    let mut to_ocr: Vec<&DiscoveredFile> = Vec::new();
    let mut cached = 0usize;
    for f in discovered {
        if let Some(&(sz, mt)) = existing.get(&f.rel_path) {
            if sz == f.size && mt == f.mtime_ns {
                cached += 1;
                continue;
            }
        }
        to_ocr.push(f);
    }

    let mut indexed = 0usize;
    let total = discovered.len();
    if !to_ocr.is_empty() {
        let mut done = cached;
        on_progress("ocr", done, total);

        for chunk in to_ocr.chunks(OCR_CHUNK_SIZE) {
            let results: Vec<(&DiscoveredFile, String)> = chunk
                .par_iter()
                .map(|&f| {
                    let txt = extract_ocr_text(&f.abs_path, fast_ocr).unwrap_or_default();
                    (f, txt)
                })
                .collect();

            let tx = conn.transaction()?;
            {
                let mut ins = tx.prepare(
                    "INSERT OR REPLACE INTO ocr_texts (rel_path, file_size, mtime_ns, text)
                     VALUES (?1, ?2, ?3, ?4)",
                )?;
                for (f, txt) in &results {
                    ins.execute(params![f.rel_path, f.size as i64, f.mtime_ns, txt])?;
                }
            }
            tx.commit()?;
            indexed += results.len();
            done += chunk.len();
            on_progress("ocr", done, total);
        }
    }

    Ok((indexed, cached))
}

pub fn load_all_vectors(
    conn: &Connection,
    canonical_root: &Path,
    embed_dim: usize,
) -> Result<Vec<StoredVector>> {
    let mut stmt = conn.prepare("SELECT rel_path, embedding FROM images ORDER BY rel_path ASC")?;
    let rows = stmt.query_map([], |row| {
        Ok((row.get::<_, String>(0)?, row.get::<_, Vec<u8>>(1)?))
    })?;

    let mut out = Vec::new();
    for r in rows.flatten() {
        let vec = decode_f16_le(&r.1);
        if vec.len() == embed_dim {
            let abs_path = canonical_root.join(&r.0);
            out.push(StoredVector {
                rel_path: r.0,
                abs_path,
                vec,
            });
        }
    }
    Ok(out)
}

pub fn load_all_ocr_texts(conn: &Connection) -> Result<HashMap<String, String>> {
    let mut stmt = conn.prepare("SELECT rel_path, text FROM ocr_texts")?;
    let rows = stmt.query_map([], |row| {
        Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
    })?;
    let mut map = HashMap::new();
    for r in rows.flatten() {
        if !r.1.is_empty() {
            map.insert(r.0, r.1);
        }
    }
    Ok(map)
}

pub fn get_or_compute_text_embedding(
    conn: Option<&Connection>,
    engine: &mut InferenceEngine,
    query: &str,
) -> Result<(Vec<f32>, bool)> {
    if let Some(c) = conn {
        if let Ok(blob) = c.query_row(
            "SELECT embedding FROM query_cache WHERE query_text = ?1",
            params![query],
            |r| r.get::<_, Vec<u8>>(0),
        ) {
            let vec = decode_f16_le(&blob);
            if vec.len() == engine.model.manifest.embed_dim {
                return Ok((vec, true));
            }
        }
    }

    let vec = engine.embed_text(query)?;
    if let Some(c) = conn {
        let blob = encode_f16_le(&vec);
        let _ = c.execute(
            "INSERT OR REPLACE INTO query_cache (query_text, embedding) VALUES (?1, ?2)",
            params![query, blob],
        );
    }
    Ok((vec, false))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_roundtrip_preserves_cosine() {
        let orig: Vec<f32> = (0..1024).map(|i| ((i as f32) * 0.013).sin()).collect();
        let norm: f32 = orig.iter().map(|x| x * x).sum::<f32>().sqrt();
        let unit: Vec<f32> = orig.iter().map(|x| x / norm).collect();

        let bytes = encode_f16_le(&unit);
        assert_eq!(bytes.len(), 2048);
        let decoded = decode_f16_le(&bytes);
        let cos: f32 = unit.iter().zip(decoded.iter()).map(|(a, b)| a * b).sum();
        assert!(cos > 0.9999, "expected cos > 0.9999, got {}", cos);
    }
}
