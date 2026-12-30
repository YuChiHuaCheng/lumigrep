use crate::manifest::ModelManifest;
use anyhow::{Context, Result, anyhow, bail};
use image::imageops::FilterType;
use image::{DynamicImage, GenericImageView, ImageDecoder, ImageFormat};
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;
use walkdir::WalkDir;

const STANDARD_EXTS: &[&str] = &["jpg", "jpeg", "png", "webp", "bmp", "gif", "tif", "tiff"];
const RAW_EXTS: &[&str] = &[
    "cr2", "cr3", "nef", "nrw", "arw", "dng", "raf", "rw2", "pef", "orf",
];

const MIN_RAW_PREVIEW_EDGE: u32 = 256;
/// Max bytes to scan from a RAW file when searching for embedded JPEG preview (32 MiB cap).
const MAX_RAW_SCAN_BYTES: usize = 32 * 1024 * 1024;

#[derive(Debug, Clone)]
pub struct DiscoveredFile {
    pub abs_path: PathBuf,
    pub rel_path: String,
    pub size: u64,
    pub mtime_ns: i64,
}

pub fn is_standard_image(path: &Path) -> bool {
    ext_lower(path)
        .map(|e| STANDARD_EXTS.contains(&e.as_str()))
        .unwrap_or(false)
}

pub fn is_raw_image(path: &Path) -> bool {
    ext_lower(path)
        .map(|e| RAW_EXTS.contains(&e.as_str()))
        .unwrap_or(false)
}

pub fn is_supported_media(path: &Path) -> bool {
    is_standard_image(path) || is_raw_image(path)
}

fn ext_lower(path: &Path) -> Option<String> {
    path.extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase())
}

pub fn file_stat(path: &Path) -> Result<(u64, i64)> {
    let meta =
        std::fs::metadata(path).with_context(|| format!("failed stat on {}", path.display()))?;
    let size = meta.len();
    let mtime_ns = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_nanos().min(i64::MAX as u128) as i64)
        .unwrap_or(0);
    Ok((size, mtime_ns))
}

pub fn discover_images(root: &Path) -> Result<Vec<DiscoveredFile>> {
    let canonical_root = std::fs::canonicalize(root)
        .with_context(|| format!("directory not found: {}", root.display()))?;
    let mut files = Vec::new();

    for entry in WalkDir::new(&canonical_root)
        .follow_links(false)
        .into_iter()
        .filter_entry(|e| {
            // Skip hidden files and hidden directories (like .git, .lumigrep.db, .DS_Store)
            if e.depth() == 0 {
                return true;
            }
            let name = e.file_name().to_string_lossy();
            !name.starts_with('.')
        })
    {
        let Ok(entry) = entry else { continue };
        if !entry.file_type().is_file() {
            continue;
        }
        let path = entry.path();
        if !is_supported_media(path) {
            continue;
        }
        let Ok((size, mtime_ns)) = file_stat(path) else {
            continue;
        };
        let rel = path
            .strip_prefix(&canonical_root)
            .unwrap_or(path)
            .to_string_lossy()
            .replace('\\', "/");
        files.push(DiscoveredFile {
            abs_path: path.to_path_buf(),
            rel_path: rel,
            size,
            mtime_ns,
        });
    }

    files.sort_by(|a, b| a.rel_path.cmp(&b.rel_path));
    Ok(files)
}

/// Pure-Rust embedded JPEG preview extractor for Camera RAW files (.cr2/.cr3/.nef/.arw/.dng/.raf/.rw2/.pef/.orf).
/// Scans JPEG SOI (FF D8 FF) segments, parses JPEG SOF0/SOF2 headers in O(1) to inspect dimensions,
/// and picks the largest embedded JPEG preview whose short edge is >= MIN_RAW_PREVIEW_EDGE.
pub fn extract_raw_preview_jpeg(path: &Path) -> Result<Vec<u8>> {
    let mut f = File::open(path).with_context(|| format!("cannot open RAW {}", path.display()))?;
    let meta_len = f.metadata().map(|m| m.len() as usize).unwrap_or(0);
    let read_len = meta_len.min(MAX_RAW_SCAN_BYTES);
    if read_len < 1024 {
        bail!(
            "RAW file {} is too small ({} bytes) to contain an embedded JPEG preview",
            path.display(),
            read_len
        );
    }

    let mut buf = vec![0u8; read_len];
    f.read_exact(&mut buf)?;

    let mut best_slice: Option<(usize, usize, u64)> = None; // (start, end, area)
    let mut i = 0usize;
    while i + 4 < buf.len() {
        // Look for JPEG SOI marker FF D8 FF followed by valid marker (E0..EF, DB, C0, C4)
        if buf[i] == 0xFF && buf[i + 1] == 0xD8 && buf[i + 2] == 0xFF {
            let m = buf[i + 3];
            let valid_next =
                (0xE0..=0xEF).contains(&m) || m == 0xDB || m == 0xC0 || m == 0xC2 || m == 0xC4;
            if valid_next {
                if let Some((end, w, h)) = parse_jpeg_extent(&buf, i) {
                    let min_edge = w.min(h);
                    let area = (w as u64) * (h as u64);
                    if min_edge >= MIN_RAW_PREVIEW_EDGE {
                        if best_slice.map(|(_, _, ba)| area > ba).unwrap_or(true) {
                            best_slice = Some((i, end, area));
                        }
                    }
                    i = end;
                    continue;
                }
            }
        }
        i += 1;
    }

    let Some((start, end, _)) = best_slice else {
        bail!(
            "no embedded JPEG preview >= {}px found in RAW {}",
            MIN_RAW_PREVIEW_EDGE,
            path.display()
        );
    };

    Ok(buf[start..end].to_vec())
}

/// Walk JPEG segments starting at `start` (pointing to FF D8) to locate SOF dimensions and EOI (FF D9).
fn parse_jpeg_extent(buf: &[u8], start: usize) -> Option<(usize, u32, u32)> {
    let mut pos = start + 2;
    let mut width: u32 = 0;
    let mut height: u32 = 0;
    let mut saw_sos = false;

    while pos + 2 <= buf.len() {
        if !saw_sos {
            if buf[pos] != 0xFF {
                return None;
            }
            // Skip fill bytes 0xFF
            while pos < buf.len() && buf[pos] == 0xFF {
                pos += 1;
            }
            if pos >= buf.len() {
                return None;
            }
            let marker = buf[pos];
            pos += 1;

            if marker == 0xD9 {
                return if width > 0 && height > 0 {
                    Some((pos, width, height))
                } else {
                    None
                };
            }
            if marker == 0x00 || (0xD0..=0xD7).contains(&marker) || marker == 0x01 {
                continue;
            }
            if pos + 2 > buf.len() {
                return None;
            }
            let seg_len = u16::from_be_bytes([buf[pos], buf[pos + 1]]) as usize;
            if seg_len < 2 || pos + seg_len > buf.len() {
                return None;
            }

            // SOF0 / SOF1 / SOF2 markers carry image height/width
            if matches!(marker, 0xC0 | 0xC1 | 0xC2) && seg_len >= 7 {
                height = u16::from_be_bytes([buf[pos + 3], buf[pos + 4]]) as u32;
                width = u16::from_be_bytes([buf[pos + 5], buf[pos + 6]]) as u32;
            }

            pos += seg_len;
            if marker == 0xDA {
                // Start of Scan: entropy-coded data follows until FF D9 (skipping FF 00 and RST markers)
                saw_sos = true;
            }
        } else {
            // Fast scan for FF D9 in entropy-coded scan stream
            let mut p = pos;
            while p + 1 < buf.len() {
                if buf[p] == 0xFF {
                    let next = buf[p + 1];
                    if next == 0xD9 {
                        return if width > 0 && height > 0 {
                            Some((p + 2, width, height))
                        } else {
                            None
                        };
                    } else if next == 0x00 || (0xD0..=0xD7).contains(&next) {
                        p += 2;
                        continue;
                    } else if next == 0xFF {
                        p += 1;
                        continue;
                    } else if next == 0xDA
                        || (0xC0..=0xCF).contains(&next)
                        || (0xE0..=0xEF).contains(&next)
                    {
                        // Progressive JPEG with multiple scans: resume marker parsing
                        pos = p;
                        saw_sos = false;
                        break;
                    }
                }
                p += 1;
            }
            if saw_sos {
                return None;
            }
        }
    }
    None
}

/// Load a standard image or Camera RAW embedded preview into a DynamicImage,
/// automatically applying EXIF Orientation so vertical portraits are upright for both CLIP and contact sheets.
pub fn load_image(path: &Path) -> Result<DynamicImage> {
    if is_raw_image(path) {
        let jpeg_bytes = extract_raw_preview_jpeg(path)?;
        let cursor = std::io::Cursor::new(&jpeg_bytes);
        let mut decoder = image::ImageReader::with_format(cursor, ImageFormat::Jpeg)
            .into_decoder()
            .with_context(|| format!("failed creating RAW JPEG decoder for {}", path.display()))?;
        let orientation = decoder
            .orientation()
            .unwrap_or(image::metadata::Orientation::NoTransforms);
        let mut img = DynamicImage::from_decoder(decoder)
            .with_context(|| format!("failed decoding RAW embedded JPEG for {}", path.display()))?;
        img.apply_orientation(orientation);
        return Ok(img);
    }

    let reader = image::ImageReader::open(path)
        .with_context(|| format!("cannot open image {}", path.display()))?
        .with_guessed_format()
        .with_context(|| format!("cannot guess format for {}", path.display()))?;
    let mut decoder = reader
        .into_decoder()
        .with_context(|| format!("cannot create decoder for {}", path.display()))?;
    let orientation = decoder
        .orientation()
        .unwrap_or(image::metadata::Orientation::NoTransforms);
    let mut img = DynamicImage::from_decoder(decoder)
        .with_context(|| format!("cannot decode image {}", path.display()))?;
    img.apply_orientation(orientation);
    Ok(img)
}

/// Preprocess a DynamicImage into a flat CHW `[3 * S * S]` float32 tensor matching manifest config.
pub fn preprocess_image(img: &DynamicImage, manifest: &ModelManifest) -> Result<Vec<f32>> {
    let size = manifest.image_size;
    let (w, h) = img.dimensions();
    if w == 0 || h == 0 {
        return Err(anyhow!("empty image dimensions {}x{}", w, h));
    }

    let resized = if manifest.resize_mode == "shortest_center_crop" {
        let scale = (size as f64) / (w.min(h) as f64);
        let nw = ((w as f64) * scale).round().max(size as f64) as u32;
        let nh = ((h as f64) * scale).round().max(size as f64) as u32;
        let r = img.resize_exact(nw, nh, FilterType::CatmullRom);
        let left = (nw - size) / 2;
        let top = (nh - size) / 2;
        r.crop_imm(left, top, size, size)
    } else {
        img.resize_exact(size, size, FilterType::CatmullRom)
    };

    let rgb = resized.to_rgb8();
    let plane = (size * size) as usize;
    let mut out = vec![0.0f32; 3 * plane];
    let mean = manifest.image_mean;
    let std = manifest.image_std;

    for (idx, px) in rgb.pixels().enumerate() {
        out[idx] = ((px[0] as f32) / 255.0 - mean[0]) / std[0];
        out[plane + idx] = ((px[1] as f32) / 255.0 - mean[1]) / std[1];
        out[2 * plane + idx] = ((px[2] as f32) / 255.0 - mean[2]) / std[2];
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_embedded_jpeg_from_synthetic_raw() {
        // Build a valid 300x300 RGB JPEG in memory and wrap it inside dummy RAW header/footer bytes.
        let img = DynamicImage::new_rgb8(300, 300);
        let mut jpeg = Vec::new();
        let mut cursor = std::io::Cursor::new(&mut jpeg);
        img.write_to(&mut cursor, ImageFormat::Jpeg).unwrap();

        let mut fake_raw = vec![0x49, 0x49, 0x2A, 0x00]; // TIFF header
        fake_raw.extend(vec![0u8; 2048]);
        fake_raw.extend(&jpeg);
        fake_raw.extend(vec![0xAA; 1024]);

        let tmp = std::env::temp_dir().join("lumigrep_test_synthetic.cr3");
        std::fs::write(&tmp, &fake_raw).unwrap();

        let extracted = extract_raw_preview_jpeg(&tmp).unwrap();
        assert_eq!(extracted, jpeg);
        let decoded = load_image(&tmp).unwrap();
        assert_eq!(decoded.dimensions(), (300, 300));
        let _ = std::fs::remove_file(&tmp);
    }
}
