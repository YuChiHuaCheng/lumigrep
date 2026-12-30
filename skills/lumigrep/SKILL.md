---
name: lumigrep
description: Search local folders of photos, screenshots, and Camera RAW files using Chinese or English natural language, reference images, or both — 100% offline with a single Rust binary and compact 110 MB Chinese-CLIP model.
---

# Using `lumigrep` as an Agent

Use `lumigrep` instead of opening dozens or thousands of local images one by one.

## First-Time Model Setup

```bash
lumigrep models download --pack pro   # 240 MB download, best fine-grained accuracy (recommended)
# or: lumigrep models download --pack lite  # 90 MB download, ultra-fast
```

## Quick Commands

- **Search by Chinese or English description**:
  ```bash
  lumigrep "海边婚礼情侣" --dir ./photos --json --top 10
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
- **Rank a subset from `fd` or `git ls-files`**:
  ```bash
  fd -0 -e jpg -e cr3 . ./photos | lumigrep "新娘特写" --dir ./photos --files0-from - --json
  ```

## Exit Codes & Thresholds

- `0`: One or more images matched.
- `1`: No image met the similarity threshold; `stderr` reports the closest match (`closest: <score> <path>`). Retry once with broader wording or `--threshold 0.20` (or `--threshold -1` for unthresholded top-N).
- `2`: Operational or argument error.
