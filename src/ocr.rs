use crate::media::{extract_raw_preview_jpeg, is_raw_image};
use anyhow::Result;
use std::path::Path;

#[cfg(target_os = "macos")]
unsafe extern "C" {
    fn lumigrep_macos_ocr_file(
        path_utf8: *const std::ffi::c_char,
        fast_mode: i32,
    ) -> *mut std::ffi::c_char;
    fn lumigrep_macos_ocr_bytes(
        data: *const u8,
        len: usize,
        fast_mode: i32,
    ) -> *mut std::ffi::c_char;
    fn lumigrep_free_cstr(ptr: *mut std::ffi::c_char);
}

/// Extract Chinese + English text from an image or Camera RAW preview.
/// - macOS: native Apple Vision Framework (VNRecognizeTextRequest, zh-Hans + zh-Hant + en-US, 0 extra deps).
/// - Windows/Linux: uses `tesseract` CLI if available on PATH (otherwise returns empty string gracefully).
pub fn extract_ocr_text(path: &Path, fast_mode: bool) -> Result<String> {
    #[cfg(target_os = "macos")]
    {
        let fast = if fast_mode { 1 } else { 0 };
        let ptr = if is_raw_image(path) {
            let Ok(bytes) = extract_raw_preview_jpeg(path) else {
                return Ok(String::new());
            };
            unsafe { lumigrep_macos_ocr_bytes(bytes.as_ptr(), bytes.len(), fast) }
        } else {
            let Some(path_str) = path.to_str() else {
                return Ok(String::new());
            };
            let Ok(cstr) = std::ffi::CString::new(path_str) else {
                return Ok(String::new());
            };
            unsafe { lumigrep_macos_ocr_file(cstr.as_ptr(), fast) }
        };

        if ptr.is_null() {
            return Ok(String::new());
        }
        let text = unsafe {
            let s = std::ffi::CStr::from_ptr(ptr).to_string_lossy().into_owned();
            lumigrep_free_cstr(ptr);
            s
        };
        Ok(text.trim().to_string())
    }

    #[cfg(not(target_os = "macos"))]
    {
        let _ = fast_mode;
        if is_raw_image(path) {
            return Ok(String::new());
        }
        let output = std::process::Command::new("tesseract")
            .arg(path)
            .arg("stdout")
            .args(["-l", "chi_sim+eng", "--psm", "3"])
            .output();
        match output {
            Ok(out) if out.status.success() => {
                Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
            }
            _ => Ok(String::new()),
        }
    }
}

pub fn ocr_backend_name() -> &'static str {
    #[cfg(target_os = "macos")]
    {
        "apple-vision (zh-Hans, zh-Hant, en-US)"
    }
    #[cfg(not(target_os = "macos"))]
    {
        "tesseract-cli (optional, chi_sim+eng)"
    }
}

/// Normalize text for case-insensitive, whitespace-tolerant CJK + English matching.
fn normalize_for_match(s: &str) -> String {
    s.to_lowercase()
        .chars()
        .map(|c| {
            if c.is_whitespace()
                || matches!(
                    c,
                    '：' | ':'
                        | '，'
                        | ','
                        | '。'
                        | '、'
                        | '（'
                        | '）'
                        | '('
                        | ')'
                        | '-'
                        | '_'
                        | '/'
                        | '|'
                )
            {
                ' '
            } else {
                c
            }
        })
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

/// Compact string with ALL spaces stripped (crucial for OCR where CJK words may have stray spaces).
fn compact_no_space(s: &str) -> String {
    normalize_for_match(s).replace(' ', "")
}

/// Score how well `ocr_text` matches `query` in `[0.0, 1.0]`, plus return a short human-readable snippet.
pub fn score_ocr_match(query: &str, ocr_text: &str) -> (f32, Option<String>) {
    let q_norm = normalize_for_match(query);
    if q_norm.is_empty() || ocr_text.trim().is_empty() {
        return (0.0, None);
    }

    let doc_norm = normalize_for_match(ocr_text);
    let doc_compact = compact_no_space(ocr_text);
    let q_compact = q_norm.replace(' ', "");

    // 1. Exact full query match (either space-normalized or space-stripped CJK)
    if (!q_compact.is_empty() && doc_compact.contains(&q_compact)) || doc_norm.contains(&q_norm) {
        let snippet = extract_snippet(ocr_text, &q_norm);
        return (1.0, snippet);
    }

    // 2. Multi-term weighted coverage (e.g. "杭州衍境 发票" -> ["杭州衍境", "发票"])
    let terms: Vec<&str> = q_norm.split_whitespace().collect();
    if terms.len() > 1 {
        let mut matched_weight = 0.0f32;
        let mut total_weight = 0.0f32;
        let mut best_term = "";
        let mut matched_count = 0usize;

        for &term in &terms {
            let t_chars = term.chars().count() as f32;
            // Longer specific terms (like a 4-char company name) carry super-linear weight
            let w = t_chars * t_chars.sqrt();
            total_weight += w;
            let t_compact = term.replace(' ', "");
            if doc_compact.contains(&t_compact) || doc_norm.contains(term) {
                matched_weight += w;
                matched_count += 1;
                if term.chars().count() > best_term.chars().count() {
                    best_term = term;
                }
            }
        }

        if matched_count > 0 && total_weight > 0.0 {
            let coverage = matched_weight / total_weight;
            // All terms matched in any order -> very high confidence (0.95)
            let score = if matched_count == terms.len() {
                0.95
            } else {
                (coverage * 0.85).min(0.85)
            };
            let snippet = extract_snippet(ocr_text, best_term);
            return (score, snippet);
        }
    }

    // 3. Fallback for single long CJK phrase (>= 4 chars) where OCR missed 1 character:
    //    check 2-char CJK bigrams and require >= 60% bigram overlap to avoid noise.
    let q_chars: Vec<char> = q_compact.chars().collect();
    if q_chars.len() >= 4 {
        let total_bigrams = q_chars.len() - 1;
        let mut hits = 0usize;
        let mut first_hit = String::new();
        for win in q_chars.windows(2) {
            let bg: String = win.iter().collect();
            if doc_compact.contains(&bg) {
                hits += 1;
                if first_hit.is_empty() {
                    first_hit = bg;
                }
            }
        }
        let ratio = (hits as f32) / (total_bigrams as f32);
        if ratio >= 0.60 {
            let snippet = extract_snippet(ocr_text, &first_hit);
            return ((ratio * 0.70).min(0.70), snippet);
        }
    }

    (0.0, None)
}

fn extract_snippet(ocr_text: &str, needle: &str) -> Option<String> {
    let clean_lines: Vec<&str> = ocr_text
        .lines()
        .map(|l| l.trim())
        .filter(|l| !l.is_empty())
        .collect();
    if clean_lines.is_empty() {
        return None;
    }

    let needle_compact = compact_no_space(needle);
    if !needle_compact.is_empty() {
        for line in &clean_lines {
            if compact_no_space(line).contains(&needle_compact) {
                return Some(truncate_chars(line, 80));
            }
        }
        // Try individual terms
        for term in needle.split_whitespace() {
            let tc = compact_no_space(term);
            if tc.is_empty() {
                continue;
            }
            for line in &clean_lines {
                if compact_no_space(line).contains(&tc) {
                    return Some(truncate_chars(line, 80));
                }
            }
        }
    }

    Some(truncate_chars(&clean_lines.join(" | "), 80))
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    let chars: Vec<char> = s.chars().collect();
    if chars.len() <= max_chars {
        s.to_string()
    } else {
        let mut out: String = chars[..max_chars].iter().collect();
        out.push('…');
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ocr_scorer_matches_chinese_company_and_multi_term() {
        let invoice_ocr = "电子发票（普通发票）\n销售方信息\n名称：杭州衍境信息技术有限公司\n统一社会信用代码：91330110MAKP7TF92K";
        let (s1, snip1) = score_ocr_match("杭州衍境", invoice_ocr);
        assert_eq!(s1, 1.0);
        assert!(snip1.unwrap().contains("杭州衍境"));

        let (s2, _) = score_ocr_match("杭州衍境 发票", invoice_ocr);
        assert!(s2 >= 0.95, "expected >= 0.95, got {}", s2);

        let (s3, _) = score_ocr_match("一只白色的猫", invoice_ocr);
        assert_eq!(s3, 0.0);
    }
}
