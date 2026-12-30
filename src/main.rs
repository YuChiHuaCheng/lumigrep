mod contact_sheet;
mod index;
mod manifest;
mod media;
mod model;
mod ocr;
mod search;
mod serve;

use anyhow::{Context, Result};
use clap::{Args, Parser, Subcommand};
use contact_sheet::write_contact_sheet;
use index::{index_directory, index_ocr_only};
use manifest::{PACK_LITE, PACK_PRO, download_model_pack, resolve_model, sha256_file};
use model::InferenceEngine;
use ocr::ocr_backend_name;
use search::{SearchRequest, run_ocr_only_search, run_search};
use std::collections::HashSet;
use std::io::{self, Read, Write};
use std::path::PathBuf;
use std::process::ExitCode;

#[derive(Parser, Debug)]
#[command(
    name = "lumigrep",
    version,
    about = "Fast, private, Chinese+English local semantic + OCR image & Camera RAW search engine"
)]
struct Cli {
    /// Directory containing a custom model bundle (manifest.json + ONNX files)
    #[arg(long, global = true, env = "LUMIGREP_MODEL_DIR")]
    model_dir: Option<PathBuf>,

    /// Built-in model tier to use: 'pro' (282 MB, highest accuracy) or 'lite' (111 MB, fastest)
    #[arg(long, global = true, env = "LUMIGREP_PACK")]
    pack: Option<String>,

    /// Number of ONNX intra-op CPU threads (0 = auto)
    #[arg(long, global = true, default_value_t = 0)]
    threads: usize,

    #[command(subcommand)]
    command: Option<Commands>,

    /// Shorthand search arguments when no subcommand is given: `lumigrep "海边婚礼" --dir ./photos`
    #[command(flatten)]
    direct_search: SearchArgs,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Pre-index images, Camera RAW previews, and (optionally) local OCR text
    Index(IndexArgs),
    /// Search images by Chinese/English description, in-image OCR text, reference image(s), or both
    Search(SearchArgs),
    /// Run a persistent JSONL stdio sidecar server (for LumiCull / desktop apps / AI agents)
    Serve {
        /// Communicate over stdin/stdout with line-delimited JSON
        #[arg(long, default_value_t = true)]
        stdio: bool,
    },
    /// Inspect, verify, or download offline model packs ('pro' or 'lite')
    Models(ModelsArgs),
}

#[derive(Args, Debug)]
struct ModelsArgs {
    #[command(subcommand)]
    action: Option<ModelsAction>,

    /// Compute and print SHA-256 checksums for the active model bundle
    #[arg(long)]
    verify: bool,
}

#[derive(Subcommand, Debug)]
enum ModelsAction {
    /// Download and verify an official offline model pack into the local cache
    Download {
        /// Model tier: 'pro' (240 MB download, best fine-grained accuracy) or 'lite' (90 MB, fastest)
        #[arg(long, default_value = "pro")]
        pack: String,

        /// Custom destination root directory (defaults to ~/.cache/lumigrep/models)
        #[arg(long)]
        dest: Option<PathBuf>,

        /// Optional GitHub mirror URL prefix (e.g. https://gh-proxy.com)
        #[arg(long, env = "LUMIGREP_MIRROR")]
        mirror: Option<String>,

        /// Re-download even if the pack is already installed
        #[arg(long)]
        force: bool,
    },
    /// List available official model packs and local OCR backend status
    List,
}

#[derive(Args, Debug)]
struct IndexArgs {
    /// Folder to scan recursively
    #[arg(short = 'd', long)]
    dir: PathBuf,

    /// Custom SQLite index path (keeps photo folder clean / works on read-only disks)
    #[arg(long)]
    index_path: Option<PathBuf>,

    /// Also extract & cache local OCR text (Chinese + English) for screenshots/invoices
    #[arg(long, env = "LUMIGREP_OCR")]
    ocr: bool,

    /// Only build the OCR text index (skips CLIP vision inference and requires no CLIP model)
    #[arg(long)]
    ocr_only: bool,

    /// Use faster, slightly less accurate OCR recognition mode
    #[arg(long)]
    fast_ocr: bool,

    /// Force re-embedding / re-OCR all images from scratch
    #[arg(long)]
    reindex: bool,

    /// Print JSON summary to stdout
    #[arg(long)]
    json: bool,

    /// Suppress progress output on stderr
    #[arg(short = 'q', long)]
    quiet: bool,
}

#[derive(Args, Debug)]
struct SearchArgs {
    /// Natural-language query (Chinese, English, mixed, or exact text inside screenshots/invoices)
    query: Option<String>,

    /// Folder to search recursively
    #[arg(short = 'd', long)]
    dir: Option<PathBuf>,

    /// Reference image(s) for reverse image search (repeatable, up to 8)
    #[arg(short = 'i', long = "image")]
    images: Vec<PathBuf>,

    /// Enable CLIP + local OCR hybrid search (finds company names, invoice titles, error codes, UI copy)
    #[arg(long, env = "LUMIGREP_OCR")]
    ocr: bool,

    /// Search purely by local OCR text (no CLIP model required, exact text matching)
    #[arg(long)]
    ocr_only: bool,

    /// Use faster OCR recognition mode when indexing new screenshots
    #[arg(long)]
    fast_ocr: bool,

    /// Maximum number of matches to return
    #[arg(long, default_value_t = 5)]
    top: usize,

    /// Similarity threshold (pass -1 to disable cutoff and always return top-N)
    #[arg(long, allow_hyphen_values = true)]
    threshold: Option<f32>,

    /// Custom SQLite index path
    #[arg(long)]
    index_path: Option<PathBuf>,

    /// Skip incremental directory scan and query existing index immediately
    #[arg(long)]
    no_index: bool,

    /// Force full reindex before searching
    #[arg(long)]
    reindex: bool,

    /// Read NUL-separated candidate paths from FILE (or '-' for stdin) and rank only those
    #[arg(long)]
    files0_from: Option<PathBuf>,

    /// Output structured JSON array to stdout
    #[arg(long)]
    json: bool,

    /// Output one matching path per line
    #[arg(long)]
    paths_only: bool,

    /// Separate output paths with NUL bytes (for `xargs -0`)
    #[arg(short = '0', long = "null")]
    null_sep: bool,

    /// Write a numbered PNG contact sheet of the matches (up to 36)
    #[arg(long)]
    contact_sheet: Option<PathBuf>,

    /// Suppress progress output on stderr
    #[arg(short = 'q', long)]
    quiet: bool,
}

fn read_files0_subset(source: &PathBuf) -> Result<HashSet<PathBuf>> {
    let mut raw = Vec::new();
    if source.as_os_str() == "-" {
        io::stdin().read_to_end(&mut raw)?;
    } else {
        raw = std::fs::read(source)
            .with_context(|| format!("failed reading --files0-from {}", source.display()))?;
    }
    let mut set = HashSet::new();
    for entry in raw.split(|&b| b == 0) {
        if entry.is_empty() {
            continue;
        }
        let s = String::from_utf8_lossy(entry);
        let p = PathBuf::from(s.as_ref());
        if let Ok(canon) = std::fs::canonicalize(&p) {
            set.insert(canon);
        }
    }
    Ok(set)
}

fn emit_search_output(resp: &search::SearchResponse, args: &SearchArgs) -> Result<ExitCode> {
    if let Some(sheet_path) = &args.contact_sheet {
        if !resp.hits.is_empty() {
            write_contact_sheet(&resp.hits, sheet_path)?;
        }
    }

    if args.json {
        println!("{}", serde_json::to_string_pretty(&resp.hits)?);
    } else if args.null_sep {
        let mut out = io::stdout().lock();
        for h in &resp.hits {
            out.write_all(h.path.as_bytes())?;
            out.write_all(&[0])?;
        }
        out.flush()?;
    } else if args.paths_only {
        for h in &resp.hits {
            println!("{}", h.path);
        }
    } else {
        for (idx, h) in resp.hits.iter().enumerate() {
            if let Some(ref snip) = h.ocr_snippet {
                println!(
                    "{:>2}. {:.4}  {}  [OCR: {}]",
                    idx + 1,
                    h.score,
                    h.path,
                    snip
                );
            } else {
                println!("{:>2}. {:.4}  {}", idx + 1, h.score, h.path);
            }
        }
    }

    if resp.hits.is_empty() {
        if let Some(miss) = &resp.closest_miss {
            eprintln!(
                "no image reached threshold; closest: {:.4} {}",
                miss.score, miss.path
            );
        } else {
            eprintln!("no candidate images found");
        }
        return Ok(ExitCode::from(1));
    }

    Ok(ExitCode::SUCCESS)
}

fn run_search_cli(
    cli_model_dir: Option<&std::path::Path>,
    cli_pack: Option<&str>,
    threads: usize,
    args: SearchArgs,
) -> Result<ExitCode> {
    let Some(dir) = args.dir.clone() else {
        anyhow::bail!("missing --dir <DIR>. Run `lumigrep --help` for usage.");
    };
    let subset_paths = match &args.files0_from {
        Some(src) => Some(read_files0_subset(src)?),
        None => None,
    };

    let req = SearchRequest {
        dir,
        index_path: args.index_path.clone(),
        query: args.query.clone(),
        images: args.images.clone(),
        top: args.top,
        threshold: args.threshold,
        no_index: args.no_index,
        reindex: args.reindex,
        use_ocr: args.ocr || args.ocr_only,
        ocr_only: args.ocr_only,
        fast_ocr: args.fast_ocr,
        subset_paths,
    };

    let quiet = args.quiet;
    let resp = if req.ocr_only {
        run_ocr_only_search(&req, |phase, done, total| {
            if !quiet {
                eprintln!("[{}] {}/{} images", phase, done, total);
            }
        })?
    } else {
        let resolved = resolve_model(cli_model_dir, cli_pack)?;
        let mut engine = InferenceEngine::new(resolved, threads)?;
        run_search(&mut engine, &req, |phase, done, total| {
            if !quiet {
                let label = if phase == "ocr" { "OCR" } else { "Indexed" };
                eprintln!("{} {}/{} images", label, done, total);
            }
        })?
    };

    emit_search_output(&resp, &args)
}

fn print_model_info(resolved: &manifest::ResolvedModel, verify: bool) -> Result<()> {
    let files = [
        ("vision", resolved.vision_path()),
        ("text", resolved.text_path()),
        ("tokenizer", resolved.tokenizer_path()),
    ];
    let mut total_bytes = 0u64;
    println!("Model : {}", resolved.manifest.name);
    println!("Source: {}", resolved.manifest.source_model);
    println!(
        "Family: {} (dim={})",
        resolved.manifest.family, resolved.manifest.embed_dim
    );
    println!("OCR   : {}", ocr_backend_name());
    println!("Dir   : {}", resolved.dir.display());
    for (label, path) in &files {
        let sz = std::fs::metadata(path)?.len();
        total_bytes += sz;
        if verify {
            let hash = sha256_file(path)?;
            println!(
                "  {:9} {:>7.2} MB  sha256:{}  {}",
                label,
                (sz as f64) / (1024.0 * 1024.0),
                hash,
                path.file_name().unwrap_or_default().to_string_lossy()
            );
        } else {
            println!(
                "  {:9} {:>7.2} MB  {}",
                label,
                (sz as f64) / (1024.0 * 1024.0),
                path.file_name().unwrap_or_default().to_string_lossy()
            );
        }
    }
    println!("Total : {:.2} MB", (total_bytes as f64) / (1024.0 * 1024.0));
    Ok(())
}

fn run() -> Result<ExitCode> {
    let cli = Cli::parse();

    match cli.command {
        Some(Commands::Models(margs)) => match margs.action {
            Some(ModelsAction::Download {
                pack,
                dest,
                mirror,
                force,
            }) => {
                let resolved =
                    download_model_pack(&pack, dest.as_deref(), mirror.as_deref(), force)?;
                print_model_info(&resolved, margs.verify)?;
                Ok(ExitCode::SUCCESS)
            }
            Some(ModelsAction::List) => {
                for spec in [PACK_PRO, PACK_LITE] {
                    let status = match resolve_model(None, Some(spec.id)) {
                        Ok(r) => format!("installed ({})", r.dir.display()),
                        Err(_) => "not installed".to_string(),
                    };
                    println!(
                        "{:<5}  {:>6} download / {:>8}  [{}]\n       {}",
                        spec.id, spec.download_mb, spec.unpacked_mb, status, spec.summary
                    );
                }
                println!("OCR    built-in [{}]", ocr_backend_name());
                Ok(ExitCode::SUCCESS)
            }
            None => {
                let resolved = resolve_model(cli.model_dir.as_deref(), cli.pack.as_deref())?;
                print_model_info(&resolved, margs.verify)?;
                Ok(ExitCode::SUCCESS)
            }
        },
        Some(Commands::Index(args)) => {
            let quiet = args.quiet;
            if args.ocr_only {
                let t0 = std::time::Instant::now();
                let (total, indexed, cached) = index_ocr_only(
                    &args.dir,
                    args.index_path.as_deref(),
                    args.reindex,
                    args.fast_ocr,
                    |_, done, total| {
                        if !quiet {
                            eprintln!("OCR {}/{} images", done, total);
                        }
                    },
                )?;
                if args.json {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&serde_json::json!({
                            "total_files": total,
                            "ocr_indexed": indexed,
                            "ocr_cached": cached,
                            "elapsed_ms": t0.elapsed().as_millis() as u64,
                            "ocr_backend": ocr_backend_name(),
                        }))?
                    );
                } else if !quiet {
                    eprintln!(
                        "Done OCR: {} indexed, {} cached ({} ms)",
                        indexed,
                        cached,
                        t0.elapsed().as_millis()
                    );
                }
                return Ok(ExitCode::SUCCESS);
            }

            let resolved = resolve_model(cli.model_dir.as_deref(), cli.pack.as_deref())?;
            let mut engine = InferenceEngine::new(resolved, cli.threads)?;
            let stats = index_directory(
                &mut engine,
                &args.dir,
                args.index_path.as_deref(),
                args.reindex,
                args.ocr,
                args.fast_ocr,
                |phase, done, total| {
                    if !quiet {
                        let label = if phase == "ocr" { "OCR" } else { "Indexed" };
                        eprintln!("{} {}/{} images", label, done, total);
                    }
                },
            )?;
            if args.json {
                println!("{}", serde_json::to_string_pretty(&stats)?);
            } else if !quiet {
                eprintln!(
                    "Done: {} indexed, {} cached, {} failed, {} stale removed, {} ocr ({} ms)",
                    stats.indexed,
                    stats.skipped_cached,
                    stats.skipped_failed,
                    stats.removed_stale,
                    stats.ocr_indexed,
                    stats.elapsed_ms
                );
            }
            Ok(ExitCode::SUCCESS)
        }
        Some(Commands::Search(args)) => run_search_cli(
            cli.model_dir.as_deref(),
            cli.pack.as_deref(),
            cli.threads,
            args,
        ),
        Some(Commands::Serve { .. }) => {
            let resolved = resolve_model(cli.model_dir.as_deref(), cli.pack.as_deref())?;
            let mut engine = InferenceEngine::new(resolved, cli.threads)?;
            serve::run_stdio_server(&mut engine)?;
            Ok(ExitCode::SUCCESS)
        }
        None => {
            if cli.direct_search.query.is_none()
                && cli.direct_search.images.is_empty()
                && cli.direct_search.dir.is_none()
            {
                use clap::CommandFactory;
                Cli::command().print_help()?;
                println!();
                return Ok(ExitCode::SUCCESS);
            }
            run_search_cli(
                cli.model_dir.as_deref(),
                cli.pack.as_deref(),
                cli.threads,
                cli.direct_search,
            )
        }
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(code) => code,
        Err(e) => {
            eprintln!("error: {:#}", e);
            ExitCode::from(2)
        }
    }
}
