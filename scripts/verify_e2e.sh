#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
BIN="$ROOT_DIR/target/release/lumigrep"
MODEL_DIR="$ROOT_DIR/models/cn-clip-rn50"
PHOTOS_DIR="$(cd "$ROOT_DIR/../../个人实验/选片系列/test-photo-set" && pwd)"
TMP_DIR="$(mktemp -d /tmp/lumigrep-e2e.XXXXXX)"
trap 'rm -rf "$TMP_DIR"' EXIT

echo "=== 1. Model verification ==="
"$BIN" models --model-dir "$MODEL_DIR" --verify

echo ""
echo "=== 2. Cold index of full test-photo-set (out-of-tree DB) ==="
INDEX_DB="$TMP_DIR/photos.db"
"$BIN" index --model-dir "$MODEL_DIR" --dir "$PHOTOS_DIR" --index-path "$INDEX_DB" --json

echo ""
echo "=== 3. Incremental re-index (should skip all cached files) ==="
"$BIN" index --model-dir "$MODEL_DIR" --dir "$PHOTOS_DIR" --index-path "$INDEX_DB" --json

echo ""
echo "=== 4. Chinese text search + numbered contact sheet PNG ==="
SHEET="$ROOT_DIR/assets/demo-contact-sheet.png"
"$BIN" "海边婚礼情侣" --model-dir "$MODEL_DIR" --dir "$PHOTOS_DIR" --index-path "$INDEX_DB" --top 6 --json --contact-sheet "$SHEET"

echo ""
echo "=== 5. Chinese query: 黑白宇航员肖像 ==="
"$BIN" "黑白宇航员肖像" --model-dir "$MODEL_DIR" --dir "$PHOTOS_DIR" --index-path "$INDEX_DB" --top 3

echo ""
echo "=== 6. Reverse image search (--image) ==="
"$BIN" --model-dir "$MODEL_DIR" --image "$PHOTOS_DIR/event_burst/IMG_0001_wedding_keep.jpg" --dir "$PHOTOS_DIR" --index-path "$INDEX_DB" --top 5

echo ""
echo "=== 7. Hybrid text + image search (Robust Z-Score fusion) ==="
"$BIN" "婚礼" --model-dir "$MODEL_DIR" --image "$PHOTOS_DIR/event_burst/IMG_0001_wedding_keep.jpg" --dir "$PHOTOS_DIR" --index-path "$INDEX_DB" --top 5 --threshold -1 --json

echo ""
echo "=== 8. Exit code 1 on unmatched query ==="
set +e
"$BIN" "太空火箭发射" --model-dir "$MODEL_DIR" --dir "$PHOTOS_DIR" --index-path "$INDEX_DB" --threshold 0.95 --quiet
EC=$?
set -e
echo "Exit code: $EC (expected 1)"
test "$EC" -eq 1

echo ""
echo "=== 9. Sidecar JSONL stdio server test (for LumiCull / Agents) ==="
printf '%s\n' \
  '{"id":1,"op":"ping"}' \
  "{\"id\":2,\"op\":\"search\",\"dir\":\"$PHOTOS_DIR\",\"index_path\":\"$INDEX_DB\",\"query\":\"沙漠沙丘风景\",\"top\":3}" \
  "{\"id\":3,\"op\":\"search\",\"dir\":\"$PHOTOS_DIR\",\"index_path\":\"$INDEX_DB\",\"query\":\"小男孩和一只狗\",\"top\":3}" \
  '{"id":4,"op":"unload_text"}' \
  '{"id":5,"op":"ping"}' \
  '{"id":6,"op":"shutdown"}' \
  | "$BIN" serve --stdio --model-dir "$MODEL_DIR"

echo ""
echo "=== ALL E2E CHECKS PASSED ==="
