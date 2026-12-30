---
name: lumigrep
description: Search local folders of photos, screenshots, invoices, and Camera RAW files using Chinese/English semantic descriptions, local OCR text (company names, error codes, UI copy), reference images, or both — 100% offline with a single Rust binary.
---

# Using `lumigrep` as an Agent

Use `lumigrep` instead of opening dozens or thousands of local images one by one.

## First-Time Model Setup

```bash
lumigrep models download --pack pro   # 240 MB download, best fine-grained accuracy (recommended)
# or: lumigrep models download --pack lite  # 90 MB download, ultra-fast
```

## Choosing the Right Mode

- **Visual content / scenes / photography** (wedding moments, people, objects, colors, lighting):
  ```bash
  lumigrep "海边婚礼情侣" --dir ./photos --json --top 10
  ```
- **Screenshots / invoices / receipts / UI copy / company names / error codes** (CLIP + local OCR hybrid):
  ```bash
  lumigrep "杭州衍境 发票" --dir ./screenshots --ocr --json --top 10
  ```
- **Exact text inside images only** (no CLIP model required, fastest for text-heavy screenshots):
  ```bash
  lumigrep "杭州衍境" --dir ./screenshots --ocr-only --json --top 10
  ```
- **Reverse image search (similar photos)**:
  ```bash
  lumigrep --image ./ref.jpg --dir ./photos --json --top 10
  ```
- **Hybrid search (text + reference image, fused via Robust Z-Score)**:
  ```bash
  lumigrep "日落逆光" --image ./ref.jpg --dir ./photos --json --top 10
  ```
- **Generate a numbered contact sheet PNG for visual inspection**:
  ```bash
  lumigrep "颁奖合影" --dir ./photos --top 12 --json --contact-sheet /tmp/lumigrep-sheet.png
  ```
  Label `N` on the contact sheet maps to item index `N - 1` in the JSON array.
- **Keep photo directories clean (e.g., SD cards or photography archives)**:
  Pass `--index-path /tmp/project.db` so `.lumigrep.db` is never written inside the photo directory.

## Exit Codes & Thresholds

- `0`: One or more images matched.
- `1`: No image met the similarity threshold; `stderr` reports the closest match (`closest: <score> <path>`). Retry once with broader wording, `--ocr`, or `--threshold -1`.
- `2`: Operational or argument error.
