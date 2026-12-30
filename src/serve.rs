use crate::contact_sheet::write_contact_sheet;
use crate::index::index_directory;
use crate::model::InferenceEngine;
use crate::ocr::ocr_backend_name;
use crate::search::{SearchRequest, run_search};
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::io::{self, BufRead, Write};
use std::path::PathBuf;

#[derive(Debug, Deserialize)]
struct RpcRequest {
    #[serde(default)]
    id: serde_json::Value,
    op: String,
    #[serde(default)]
    dir: Option<PathBuf>,
    #[serde(default)]
    index_path: Option<PathBuf>,
    #[serde(default)]
    query: Option<String>,
    #[serde(default)]
    images: Vec<PathBuf>,
    #[serde(default)]
    top: Option<usize>,
    #[serde(default)]
    threshold: Option<f32>,
    #[serde(default)]
    reindex: bool,
    #[serde(default)]
    no_index: bool,
    #[serde(default)]
    ocr: bool,
    #[serde(default)]
    ocr_only: bool,
    #[serde(default)]
    fast_ocr: bool,
    #[serde(default)]
    contact_sheet: Option<PathBuf>,
}

#[derive(Debug, Serialize)]
struct RpcResponse {
    id: serde_json::Value,
    ok: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    event: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    result: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
}

fn write_line(out: &mut impl Write, resp: &RpcResponse) -> Result<()> {
    serde_json::to_writer(&mut *out, resp)?;
    out.write_all(b"\n")?;
    out.flush()?;
    Ok(())
}

/// Line-delimited JSONL stdio sidecar server for LumiCull Electron / AI Agents.
pub fn run_stdio_server(engine: &mut InferenceEngine) -> Result<()> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = io::BufWriter::new(stdout.lock());

    for line in stdin.lock().lines() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }

        let req: RpcRequest = match serde_json::from_str(trimmed) {
            Ok(r) => r,
            Err(e) => {
                write_line(
                    &mut out,
                    &RpcResponse {
                        id: serde_json::Value::Null,
                        ok: false,
                        event: None,
                        result: None,
                        error: Some(format!("invalid JSON request: {}", e)),
                    },
                )?;
                continue;
            }
        };

        let id = req.id.clone();
        match req.op.as_str() {
            "ping" => {
                write_line(
                    &mut out,
                    &RpcResponse {
                        id,
                        ok: true,
                        event: None,
                        result: Some(serde_json::json!({
                            "version": env!("CARGO_PKG_VERSION"),
                            "model": engine.model.manifest.name,
                            "embed_dim": engine.model.manifest.embed_dim,
                            "vision_loaded": engine.is_vision_loaded(),
                            "text_loaded": engine.is_text_loaded(),
                            "ocr_backend": ocr_backend_name(),
                        })),
                        error: None,
                    },
                )?;
            }
            "model_info" => {
                write_line(
                    &mut out,
                    &RpcResponse {
                        id,
                        ok: true,
                        event: None,
                        result: Some(serde_json::json!({
                            "dir": engine.model.dir,
                            "manifest": engine.model.manifest,
                            "ocr_backend": ocr_backend_name(),
                        })),
                        error: None,
                    },
                )?;
            }
            "unload_text" => {
                engine.unload_text();
                write_line(
                    &mut out,
                    &RpcResponse {
                        id,
                        ok: true,
                        event: None,
                        result: Some(serde_json::json!({ "text_loaded": false })),
                        error: None,
                    },
                )?;
            }
            "unload_all" => {
                engine.unload_all();
                write_line(
                    &mut out,
                    &RpcResponse {
                        id,
                        ok: true,
                        event: None,
                        result: Some(
                            serde_json::json!({ "vision_loaded": false, "text_loaded": false }),
                        ),
                        error: None,
                    },
                )?;
            }
            "index" => {
                let Some(dir) = req.dir else {
                    write_line(
                        &mut out,
                        &RpcResponse {
                            id,
                            ok: false,
                            event: None,
                            result: None,
                            error: Some("missing required field 'dir'".to_string()),
                        },
                    )?;
                    continue;
                };
                let pid = id.clone();
                let res = index_directory(
                    engine,
                    &dir,
                    req.index_path.as_deref(),
                    req.reindex,
                    req.ocr,
                    req.fast_ocr,
                    |phase, done, total| {
                        let _ = write_line(
                            &mut out,
                            &RpcResponse {
                                id: pid.clone(),
                                ok: true,
                                event: Some("progress"),
                                result: Some(serde_json::json!({
                                    "phase": phase,
                                    "done": done,
                                    "total": total,
                                })),
                                error: None,
                            },
                        );
                    },
                );
                match res {
                    Ok(stats) => write_line(
                        &mut out,
                        &RpcResponse {
                            id,
                            ok: true,
                            event: None,
                            result: Some(serde_json::to_value(stats)?),
                            error: None,
                        },
                    )?,
                    Err(e) => write_line(
                        &mut out,
                        &RpcResponse {
                            id,
                            ok: false,
                            event: None,
                            result: None,
                            error: Some(format!("{:#}", e)),
                        },
                    )?,
                }
            }
            "search" | "similar" => {
                let Some(dir) = req.dir else {
                    write_line(
                        &mut out,
                        &RpcResponse {
                            id,
                            ok: false,
                            event: None,
                            result: None,
                            error: Some("missing required field 'dir'".to_string()),
                        },
                    )?;
                    continue;
                };
                let sreq = SearchRequest {
                    dir,
                    index_path: req.index_path,
                    query: req.query,
                    images: req.images,
                    top: req.top.unwrap_or(10),
                    threshold: req.threshold,
                    no_index: req.no_index,
                    reindex: req.reindex,
                    use_ocr: req.ocr,
                    ocr_only: req.ocr_only,
                    fast_ocr: req.fast_ocr,
                    subset_paths: None,
                };
                match run_search(engine, &sreq, |_, _, _| {}) {
                    Ok(resp) => {
                        if let Some(sheet) = req.contact_sheet {
                            if !resp.hits.is_empty() {
                                let _ = write_contact_sheet(&resp.hits, &sheet);
                            }
                        }
                        write_line(
                            &mut out,
                            &RpcResponse {
                                id,
                                ok: true,
                                event: None,
                                result: Some(serde_json::to_value(resp)?),
                                error: None,
                            },
                        )?;
                    }
                    Err(e) => write_line(
                        &mut out,
                        &RpcResponse {
                            id,
                            ok: false,
                            event: None,
                            result: None,
                            error: Some(format!("{:#}", e)),
                        },
                    )?,
                }
            }
            "shutdown" => {
                write_line(
                    &mut out,
                    &RpcResponse {
                        id,
                        ok: true,
                        event: None,
                        result: Some(serde_json::json!({ "bye": true })),
                        error: None,
                    },
                )?;
                break;
            }
            other => {
                write_line(
                    &mut out,
                    &RpcResponse {
                        id,
                        ok: false,
                        event: None,
                        result: None,
                        error: Some(format!("unknown op '{}'", other)),
                    },
                )?;
            }
        }
    }

    Ok(())
}
