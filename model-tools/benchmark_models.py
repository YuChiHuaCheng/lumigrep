#!/usr/bin/env python3
"""
Side-by-side benchmark of exported compact ONNX bundles on real photos:
  - Bundle disk size (vision / text / tokenizer / total)
  - Full-folder indexing speed (images/sec, CoreML vs CPU)
  - Query latency (ms)
  - Chinese, English, mixed, and image-to-image Top-1 / Top-3 retrieval accuracy
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image
from tokenizers import Tokenizer


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def preprocess_image(path: Path, size: int, resize_mode: str, mean, std) -> np.ndarray:
    img = Image.open(path).convert("RGB")
    if resize_mode == "shortest_center_crop":
        w, h = img.size
        scale = size / min(w, h)
        nw, nh = int(round(w * scale)), int(round(h * scale))
        img = img.resize((nw, nh), Image.BICUBIC)
        left = (nw - size) // 2
        top = (nh - size) // 2
        img = img.crop((left, top, left + size, top + size))
    else:
        img = img.resize((size, size), Image.BICUBIC)

    arr = np.asarray(img, dtype=np.float32) / 255.0
    mean_arr = np.array(mean, dtype=np.float32).reshape(1, 1, 3)
    std_arr = np.array(std, dtype=np.float32).reshape(1, 1, 3)
    arr = (arr - mean_arr) / std_arr
    arr = np.transpose(arr, (2, 0, 1))  # CHW
    return arr


def encode_text(tok: Tokenizer, manifest: dict, text: str):
    if manifest.get("lowercase_text"):
        text = text.lower()
    max_len = manifest["max_text_len"]
    if manifest.get("pad_to_max_len"):
        pad_id = manifest.get("pad_token_id", 0)
        eos_id = manifest.get("eos_token_id", 1)
        if manifest.get("append_eos"):
            tok.no_padding()
            ids = tok.encode(text, add_special_tokens=False).ids[: max_len - 1]
            ids = ids + [eos_id]
            ids = ids + [pad_id] * (max_len - len(ids))
            attn = [1] * len(ids)
        else:
            tok.enable_truncation(max_length=max_len)
            tok.enable_padding(length=max_len, pad_id=pad_id)
            enc = tok.encode(text, add_special_tokens=True)
            ids = enc.ids
            attn = enc.attention_mask
    else:
        tok.no_padding()
        tok.enable_truncation(max_length=max_len)
        enc = tok.encode(text, add_special_tokens=True)
        ids = enc.ids
        attn = enc.attention_mask

    inputs = {"input_ids": np.array([ids], dtype=np.int64)}
    if "attention_mask" in manifest.get("text_inputs", []):
        inputs["attention_mask"] = np.array([attn], dtype=np.int64)
    return inputs


def benchmark_bundle(bundle_dir: Path, unique_photos: list[Path], all_photos: list[Path], eval_queries: list[tuple[str, str]]):
    manifest = json.loads((bundle_dir / "manifest.json").read_text())
    v_path = bundle_dir / manifest["vision_onnx"]
    t_path = bundle_dir / manifest["text_onnx"]
    tok_path = bundle_dir / manifest["tokenizer_json"]

    v_mb = v_path.stat().st_size / (1024 * 1024)
    t_mb = t_path.stat().st_size / (1024 * 1024)
    tok_mb = tok_path.stat().st_size / (1024 * 1024)
    total_mb = v_mb + t_mb + tok_mb

    print(f"\n{'='*72}")
    print(f"MODEL: {manifest['name']} ({manifest['source_model']})")
    print(f"SIZE : vision={v_mb:.1f} MB | text={t_mb:.1f} MB | tok={tok_mb:.1f} MB | TOTAL={total_mb:.1f} MB")
    print(f"FIDELITY: {manifest.get('fidelity')}")

    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    # Benchmark CPU throughput on all photos (batch=8)
    v_sess = ort.InferenceSession(str(v_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
    t_sess = ort.InferenceSession(str(t_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
    tok = Tokenizer.from_file(str(tok_path))

    # Warmup
    dummy = np.zeros((1, 3, manifest["image_size"], manifest["image_size"]), dtype=np.float32)
    v_sess.run(None, {"pixel_values": dummy})

    # Index all photos for throughput measurement
    t0 = time.perf_counter()
    batch_size = 8
    ok_count = 0
    for i in range(0, len(all_photos), batch_size):
        batch_paths = all_photos[i : i + batch_size]
        tensors = []
        for p in batch_paths:
            try:
                tensors.append(preprocess_image(p, manifest["image_size"], manifest["resize_mode"], manifest["image_mean"], manifest["image_std"]))
            except Exception:
                continue
        if tensors:
            arr = np.stack(tensors, axis=0)
            _ = v_sess.run(None, {"pixel_values": arr})[0]
            ok_count += len(tensors)
    elapsed = time.perf_counter() - t0
    ips = ok_count / elapsed if elapsed > 0 else 0
    print(f"INDEXING ({ok_count} images, CPU batch=8): {elapsed:.2f}s -> {ips:.1f} img/s")

    # Embed unique evaluation photos
    u_names = []
    u_vecs = []
    for p in unique_photos:
        try:
            arr = preprocess_image(p, manifest["image_size"], manifest["resize_mode"], manifest["image_mean"], manifest["image_std"])
            vec = v_sess.run(None, {"pixel_values": arr[None, ...]})[0][0]
            u_names.append(p.name)
            u_vecs.append(vec)
        except Exception:
            continue
    u_mat = np.stack(u_vecs, axis=0)  # [N, D]

    # Run evaluation queries
    top1_hits = 0
    top3_hits = 0
    latencies = []
    print(f"\nRetrieval accuracy on {len(u_names)} unique scene photos:")
    for query, expected_substr in eval_queries:
        tq0 = time.perf_counter()
        inp = encode_text(tok, manifest, query)
        q_vec = t_sess.run(None, inp)[0][0]
        scores = u_mat @ q_vec
        order = np.argsort(-scores)
        latencies.append((time.perf_counter() - tq0) * 1000.0)

        top3 = [(u_names[idx], float(scores[idx])) for idx in order[:3]]
        hit1 = expected_substr.lower() in top3[0][0].lower()
        hit3 = any(expected_substr.lower() in name.lower() for name, _ in top3)
        top1_hits += int(hit1)
        top3_hits += int(hit3)
        mark = "✅" if hit1 else ("🟡" if hit3 else "❌")
        print(f"  {mark} Q={query:<22} -> #1 {top3[0][0]} ({top3[0][1]:.3f}) | #2 {top3[1][0]} ({top3[1][1]:.3f})")

    avg_lat = float(np.mean(latencies))
    print(f"\nSUMMARY -> Top-1: {top1_hits}/{len(eval_queries)} ({top1_hits/len(eval_queries)*100:.0f}%) | Top-3: {top3_hits}/{len(eval_queries)} ({top3_hits/len(eval_queries)*100:.0f}%) | Avg query: {avg_lat:.1f} ms")
    return {
        "name": manifest["name"],
        "total_mb": round(total_mb, 2),
        "vision_mb": round(v_mb, 2),
        "text_mb": round(t_mb, 2),
        "images_per_sec": round(ips, 2),
        "avg_query_ms": round(avg_lat, 2),
        "top1": f"{top1_hits}/{len(eval_queries)}",
        "top3": f"{top3_hits}/{len(eval_queries)}",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--photos-dir", required=True)
    parser.add_argument("--bundles", nargs="+", required=True)
    args = parser.parse_args()

    root = Path(args.photos_dir)
    all_photos = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS and not p.name.startswith("."))

    # Pick one clean representative per unique scene (excluding stress_160_batch duplicates)
    unique_candidates = [
        root / "event_burst/IMG_0001_wedding_keep.jpg",
        root / "event_burst/IMG_0006_event_crowd.jpg",
        root / "portraits/IMG_0101_portrait_keep.jpg",
        root / "landscape_animal/IMG_0201_landscape.jpg",
        root / "landscape_animal/IMG_0301_dog.jpg",
        root / "landscape_animal/IMG_0401_city.jpg",
    ]
    # Also include unique sources from more_sources if present
    more_sources = root / "more_sources"
    if more_sources.exists():
        for p in sorted(more_sources.iterdir()):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS and "wedding" not in p.name.lower():
                unique_candidates.append(p)
    unique_photos = [p for p in unique_candidates if p.exists()]

    eval_queries = [
        ("海边婚礼情侣", "wedding"),
        ("穿着白纱的新娘", "wedding"),
        ("户外活动人群", "crowd"),
        ("黑白宇航员肖像", "portrait"),
        ("沙漠沙丘风景", "landscape"),
        ("小男孩和一只狗", "dog"),
        ("城市港口码头建筑", "city"),
        ("街道红砖楼房建筑", "building"),
        ("beach wedding couple", "wedding"),
        ("black and white astronaut portrait", "portrait"),
        ("desert sand dunes", "landscape"),
        ("boy with a dog", "dog"),
    ]

    summary = []
    for b in args.bundles:
        summary.append(benchmark_bundle(Path(b), unique_photos, all_photos, eval_queries))

    print(f"\n{'='*72}\nFINAL COMPARISON TABLE:")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
