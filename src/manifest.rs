use anyhow::{Context, Result, bail};
use flate2::read::GzDecoder;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::Command;

pub const RELEASE_BASE_URL: &str =
    "https://github.com/YuChiHuaCheng/lumigrep/releases/download/v0.1.0";

#[derive(Debug, Clone, Copy)]
pub struct ModelPackSpec {
    pub id: &'static str,
    pub dir_name: &'static str,
    pub archive_name: &'static str,
    pub sha256: &'static str,
    pub download_mb: &'static str,
    pub unpacked_mb: &'static str,
    pub summary: &'static str,
}

pub const PACK_PRO: ModelPackSpec = ModelPackSpec {
    id: "pro",
    dir_name: "cn-clip-vit-b-16",
    archive_name: "lumigrep-model-pro-cn-clip-vit-b-16-v0.1.0.tar.gz",
    sha256: "a184c16fd6acca9de8d44093c8778d95f4f9cd5720cab30f5769350a70c3e19d",
    download_mb: "240 MB",
    unpacked_mb: "281.7 MB",
    summary: "Chinese-CLIP ViT-B/16 (selective INT8 vision + lossless FP16 text) — best fine-grained accuracy",
};

pub const PACK_LITE: ModelPackSpec = ModelPackSpec {
    id: "lite",
    dir_name: "cn-clip-rn50",
    archive_name: "lumigrep-model-lite-cn-clip-rn50-v0.1.0.tar.gz",
    sha256: "5183334a6340c8bdadb43c9e99caa1fa99475e990550e84a9a94c2f2ff80326f",
    download_mb: "90 MB",
    unpacked_mb: "110.6 MB",
    summary: "Chinese-CLIP RN50 (FP16 vision + INT8 text) — ultra-fast & compact",
};

pub fn pack_spec(pack: &str) -> Result<ModelPackSpec> {
    match pack.to_ascii_lowercase().as_str() {
        "pro" | "vit-b-16" | "cn-clip-vit-b-16" => Ok(PACK_PRO),
        "lite" | "rn50" | "cn-clip-rn50" => Ok(PACK_LITE),
        other => bail!(
            "unknown model pack '{}'. Choose 'pro' (282 MB, highest accuracy) or 'lite' (111 MB, fastest).",
            other
        ),
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelManifest {
    pub name: String,
    #[serde(default)]
    pub source_model: String,
    pub family: String,
    pub embed_dim: usize,
    pub image_size: u32,
    #[serde(default = "default_resize_mode")]
    pub resize_mode: String,
    pub image_mean: [f32; 3],
    pub image_std: [f32; 3],
    pub vision_onnx: String,
    pub text_onnx: String,
    pub tokenizer_json: String,
    #[serde(default = "default_max_text_len")]
    pub max_text_len: usize,
    #[serde(default)]
    pub pad_to_max_len: bool,
    #[serde(default)]
    pub pad_token_id: u32,
    #[serde(default)]
    pub eos_token_id: Option<u32>,
    #[serde(default)]
    pub append_eos: bool,
    #[serde(default)]
    pub lowercase_text: bool,
    #[serde(default = "default_text_inputs")]
    pub text_inputs: Vec<String>,
    #[serde(default = "default_text_threshold")]
    pub default_text_threshold: f32,
    #[serde(default = "default_image_threshold")]
    pub default_image_threshold: f32,
}

fn default_resize_mode() -> String {
    "shortest_center_crop".to_string()
}

fn default_max_text_len() -> usize {
    52
}

fn default_text_inputs() -> Vec<String> {
    vec!["input_ids".to_string()]
}

fn default_text_threshold() -> f32 {
    0.24
}

fn default_image_threshold() -> f32 {
    0.65
}

#[derive(Debug, Clone)]
pub struct ResolvedModel {
    pub dir: PathBuf,
    pub manifest: ModelManifest,
}

impl ResolvedModel {
    pub fn vision_path(&self) -> PathBuf {
        self.dir.join(&self.manifest.vision_onnx)
    }

    pub fn text_path(&self) -> PathBuf {
        self.dir.join(&self.manifest.text_onnx)
    }

    pub fn tokenizer_path(&self) -> PathBuf {
        self.dir.join(&self.manifest.tokenizer_json)
    }
}

pub fn default_cache_models_dir() -> PathBuf {
    if let Ok(xdg) = std::env::var("XDG_CACHE_HOME") {
        if !xdg.trim().is_empty() {
            return PathBuf::from(xdg).join("lumigrep").join("models");
        }
    }
    dirs::cache_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join("lumigrep")
        .join("models")
}

/// Resolve a model directory using:
/// 1. Explicit `--model-dir` or `LUMIGREP_MODEL_DIR`
/// 2. Selected `--pack` (`pro` or `lite`), otherwise prefers `pro` then `lite`
///    across `<exe_dir>/models`, `./models`, and `~/.cache/lumigrep/models`.
pub fn resolve_model(explicit_dir: Option<&Path>, pack: Option<&str>) -> Result<ResolvedModel> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Some(d) = explicit_dir {
        candidates.push(d.to_path_buf());
    } else {
        if let Ok(env_dir) = std::env::var("LUMIGREP_MODEL_DIR") {
            if !env_dir.trim().is_empty() && pack.is_none() {
                candidates.push(PathBuf::from(env_dir));
            }
        }

        let dir_names: Vec<&str> = match pack {
            Some(p) => {
                let spec = pack_spec(p)?;
                vec![spec.dir_name, spec.id]
            }
            None => vec![
                PACK_PRO.dir_name,
                PACK_LITE.dir_name,
                PACK_PRO.id,
                PACK_LITE.id,
            ],
        };

        let mut roots: Vec<PathBuf> = Vec::new();
        if let Ok(exe) = std::env::current_exe() {
            if let Some(parent) = exe.parent() {
                roots.push(parent.join("models"));
            }
        }
        roots.push(PathBuf::from("models"));
        roots.push(default_cache_models_dir());

        for name in &dir_names {
            for r in &roots {
                candidates.push(r.join(name));
            }
        }
    }

    for dir in &candidates {
        let manifest_path = dir.join("manifest.json");
        if manifest_path.is_file() {
            let raw = std::fs::read_to_string(&manifest_path)
                .with_context(|| format!("failed reading {}", manifest_path.display()))?;
            let manifest: ModelManifest = serde_json::from_str(&raw)
                .with_context(|| format!("invalid JSON in {}", manifest_path.display()))?;
            let resolved = ResolvedModel {
                dir: dir.clone(),
                manifest,
            };
            for required in [
                resolved.vision_path(),
                resolved.text_path(),
                resolved.tokenizer_path(),
            ] {
                if !required.is_file() {
                    bail!(
                        "model bundle at {} is missing required file {}",
                        dir.display(),
                        required.display()
                    );
                }
            }
            return Ok(resolved);
        }
    }

    let hint_pack = pack.unwrap_or("pro");
    bail!(
        "no lumigrep model bundle found{}.\n\
         Download an official offline model pack with:\n\n\
           lumigrep models download --pack {}\n\n\
         Available packs:\n\
           - pro  ({} download / {}) : {}\n\
           - lite ({} download / {}) : {}\n\n\
         Or pass --model-dir <PATH> / LUMIGREP_MODEL_DIR.",
        pack.map(|p| format!(" for pack '{}'", p))
            .unwrap_or_default(),
        hint_pack,
        PACK_PRO.download_mb,
        PACK_PRO.unpacked_mb,
        PACK_PRO.summary,
        PACK_LITE.download_mb,
        PACK_LITE.unpacked_mb,
        PACK_LITE.summary,
    );
}

/// Download, SHA-256 verify, and atomically unpack an official model pack into the cache directory.
pub fn download_model_pack(
    pack: &str,
    dest_root: Option<&Path>,
    mirror_prefix: Option<&str>,
    force: bool,
) -> Result<ResolvedModel> {
    let spec = pack_spec(pack)?;
    let root = dest_root
        .map(PathBuf::from)
        .unwrap_or_else(default_cache_models_dir);
    let final_dir = root.join(spec.dir_name);

    if !force && final_dir.join("manifest.json").is_file() {
        eprintln!(
            "Model pack '{}' is already installed at {} (pass --force to re-download).",
            spec.id,
            final_dir.display()
        );
        return resolve_model(Some(&final_dir), None);
    }

    std::fs::create_dir_all(&root)
        .with_context(|| format!("failed creating model cache dir {}", root.display()))?;

    let raw_url = format!("{}/{}", RELEASE_BASE_URL, spec.archive_name);
    let url = match mirror_prefix.filter(|s| !s.trim().is_empty()) {
        Some(prefix) => {
            let p = prefix.trim_end_matches('/');
            format!("{}/{}", p, raw_url)
        }
        None => raw_url,
    };

    let tmp_archive = root.join(format!(".{}.download.tar.gz", spec.dir_name));
    let tmp_extract = root.join(format!(".{}.extract", spec.dir_name));
    let _ = std::fs::remove_file(&tmp_archive);
    let _ = std::fs::remove_dir_all(&tmp_extract);

    eprintln!(
        "Downloading '{}' ({}) from:\n  {}",
        spec.id, spec.download_mb, url
    );

    let status = Command::new("curl")
        .args([
            "-fL",
            "--retry",
            "3",
            "--retry-delay",
            "2",
            "--progress-bar",
            "-o",
        ])
        .arg(&tmp_archive)
        .arg(&url)
        .status()
        .context("failed spawning `curl` to download model pack (is curl installed?)")?;

    if !status.success() {
        let _ = std::fs::remove_file(&tmp_archive);
        bail!(
            "download failed (curl exit {}). You can retry with --mirror <PREFIX> or download {} manually.",
            status,
            url
        );
    }

    eprintln!("Verifying SHA-256 checksum ...");
    let actual = sha256_file(&tmp_archive)?;
    if actual != spec.sha256 {
        let _ = std::fs::remove_file(&tmp_archive);
        bail!(
            "SHA-256 mismatch for {}!\n  expected: {}\n  actual  : {}",
            spec.archive_name,
            spec.sha256,
            actual
        );
    }

    eprintln!("Extracting into {} ...", final_dir.display());
    std::fs::create_dir_all(&tmp_extract)?;
    let file = File::open(&tmp_archive)?;
    let gz = GzDecoder::new(file);
    let mut archive = tar::Archive::new(gz);
    archive
        .unpack(&tmp_extract)
        .context("failed extracting model archive")?;
    let _ = std::fs::remove_file(&tmp_archive);

    if final_dir.exists() {
        std::fs::remove_dir_all(&final_dir)?;
    }
    std::fs::rename(&tmp_extract, &final_dir)?;
    eprintln!("Installed '{}' at {}", spec.id, final_dir.display());

    resolve_model(Some(&final_dir), None)
}

pub fn sha256_file(path: &Path) -> Result<String> {
    let mut f = File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 65536];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let digest = hasher.finalize();
    Ok(digest.iter().map(|b| format!("{:02x}", b)).collect())
}
