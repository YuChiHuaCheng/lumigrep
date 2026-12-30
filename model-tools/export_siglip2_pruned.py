#!/usr/bin/env python3
"""
Export & compress google/siglip2-base-patch16-224 (or patch32-256) with:
  1) Exact CJK + English vocabulary pruning (256k -> ~40k-60k tokens, ZERO retraining, ~100% fidelity on ZH/EN)
  2) Selective INT8 dynamic quantization on Vision (keeping patch embed & final projection FP32)
  3) INT8 dynamic quantization on Pruned Text tower
Produces:
  - vision.onnx
  - text.onnx
  - tokenizer.json (pruned, directly loadable by Rust `tokenizers` crate!)
  - manifest.json
"""
import argparse
import json
import re
import shutil
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic, QuantType
import torch
import torch.nn as nn
from tokenizers import Tokenizer
from transformers import AutoModel, AutoTokenizer, AutoImageProcessor


def is_kept_piece(piece: str) -> bool:
    """
    Keep:
      - Special tokens (<...>, [...]) including all 256 byte fallback tokens (<0x00>..<0xFF>)
      - Pure ASCII / English / digits / punctuation (including SentencePiece space marker ▁)
      - CJK Unified Ideographs, CJK Extensions, CJK punctuation, Fullwidth ASCII/punctuation
    Drop:
      - Arabic, Cyrillic, Devanagari, Thai, Hebrew, Hangul, Greek, Georgian, etc.
    """
    if not piece:
        return True
    if (piece.startswith("<") and piece.endswith(">")) or (piece.startswith("[") and piece.endswith("]")):
        return True
    # Strip SentencePiece leading whitespace symbol
    s = piece.replace("\u2581", "")
    if not s:
        return True
    for ch in s:
        cp = ord(ch)
        if cp <= 0x007F:  # Basic ASCII (English, digits, punctuation)
            continue
        if 0x00A0 <= cp <= 0x00FF:  # Latin-1 punctuation / accents
            continue
        if 0x2000 <= cp <= 0x206F:  # General punctuation (—, …, “, ”)
            continue
        if 0x3000 <= cp <= 0x303F:  # CJK Symbols and Punctuation
            continue
        if 0x3400 <= cp <= 0x4DBF:  # CJK Unified Ideographs Extension A
            continue
        if 0x4E00 <= cp <= 0x9FFF:  # CJK Unified Ideographs
            continue
        if 0xF900 <= cp <= 0xFAFF:  # CJK Compatibility Ideographs
            continue
        if 0xFE30 <= cp <= 0xFE4F:  # CJK Compatibility Forms
            continue
        if 0xFF00 <= cp <= 0xFFEF:  # Halfwidth and Fullwidth Forms
            continue
        return False
    return True


def prune_tokenizer_json(tok_json_path: Path, out_tok_json_path: Path):
    """
    Prunes a HuggingFace tokenizer.json (supporting both Unigram and BPE models).
    Returns:
      kept_old_ids: list[int] mapping new_id -> old_id
      old_to_new:   dict[int, int]
    """
    data = json.loads(tok_json_path.read_text(encoding="utf-8"))
    model_cfg = data["model"]
    model_type = model_cfg["type"]

    added_special_ids = set()
    for item in data.get("added_tokens", []):
        added_special_ids.add(int(item["id"]))

    if model_type == "Unigram":
        vocab = model_cfg["vocab"]  # list of [piece, score]
        kept_old_ids = []
        new_vocab = []
        old_to_new = {}
        unk_old = model_cfg.get("unk_id", 0)
        for old_id, entry in enumerate(vocab):
            piece = entry[0]
            if old_id in added_special_ids or old_id == unk_old or old_id < 260 or is_kept_piece(piece):
                new_id = len(kept_old_ids)
                old_to_new[old_id] = new_id
                kept_old_ids.append(old_id)
                new_vocab.append(entry)
        model_cfg["vocab"] = new_vocab
        if unk_old in old_to_new:
            model_cfg["unk_id"] = old_to_new[unk_old]

    elif model_type == "BPE":
        vocab = model_cfg["vocab"]  # dict piece -> old_id
        merges = model_cfg.get("merges", [])
        # Build id->piece
        id_to_piece = {int(v): k for k, v in vocab.items()}
        max_id = max(id_to_piece.keys())

        # Initial keep set
        keep_pieces = set()
        for old_id, piece in id_to_piece.items():
            if old_id in added_special_ids or old_id < 260 or is_kept_piece(piece):
                keep_pieces.add(piece)

        # Normalize merges (can be list of "a b" strings or ["a", "b"] pairs)
        parsed_merges = []
        for m in merges:
            if isinstance(m, str):
                parts = m.split(" ")
                if len(parts) == 2:
                    parsed_merges.append((parts[0], parts[1], m))
            elif isinstance(m, list) and len(m) == 2:
                parsed_merges.append((m[0], m[1], m))

        # Closure: if a merged token (a+b) is kept, ensure both parents a and b are kept!
        # Iterate backwards so dependencies propagate cleanly.
        changed = True
        while changed:
            changed = False
            for a, b, _ in reversed(parsed_merges):
                merged = a + b
                if merged in keep_pieces:
                    if a not in keep_pieces:
                        keep_pieces.add(a)
                        changed = True
                    if b not in keep_pieces:
                        keep_pieces.add(b)
                        changed = True

        # Rebuild ordered vocab (preserving original ID order)
        kept_old_ids = []
        new_vocab = {}
        old_to_new = {}
        for old_id in range(max_id + 1):
            piece = id_to_piece.get(old_id)
            if piece is not None and piece in keep_pieces:
                new_id = len(kept_old_ids)
                old_to_new[old_id] = new_id
                kept_old_ids.append(old_id)
                new_vocab[piece] = new_id

        # Keep only merges where a, b, and a+b are all kept
        new_merges = []
        for a, b, orig in parsed_merges:
            if a in new_vocab and b in new_vocab and (a + b) in new_vocab:
                new_merges.append(orig)

        model_cfg["vocab"] = new_vocab
        model_cfg["merges"] = new_merges
    else:
        raise ValueError(f"Unsupported tokenizer model type: {model_type}")

    # Remap added_tokens IDs
    new_added = []
    for item in data.get("added_tokens", []):
        oid = int(item["id"])
        if oid in old_to_new:
            item = dict(item)
            item["id"] = old_to_new[oid]
            new_added.append(item)
    data["added_tokens"] = new_added

    # Remap post_processor special_tokens IDs if present
    pp = data.get("post_processor")
    if isinstance(pp, dict):
        def remap_pp(obj):
            if isinstance(obj, dict):
                if "special_tokens" in obj and isinstance(obj["special_tokens"], dict):
                    for st in obj["special_tokens"].values():
                        if isinstance(st, dict) and "ids" in st:
                            st["ids"] = [old_to_new.get(int(i), i) for i in st["ids"]]
                for v in obj.values():
                    remap_pp(v)
            elif isinstance(obj, list):
                for v in obj:
                    remap_pp(v)
        remap_pp(pp)

    # Remap padding pad_id if present
    pad_cfg = data.get("padding")
    if isinstance(pad_cfg, dict) and "pad_id" in pad_cfg:
        pid = int(pad_cfg["pad_id"])
        if pid in old_to_new:
            pad_cfg["pad_id"] = old_to_new[pid]

    out_tok_json_path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return kept_old_ids, old_to_new


class VisionWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        feats = self.model.get_image_features(pixel_values=pixel_values)
        if not isinstance(feats, torch.Tensor):
            feats = feats.pooler_output if hasattr(feats, "pooler_output") else feats[0]
        feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        return feats


class TextWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        feats = self.model.get_text_features(input_ids=input_ids)
        if not isinstance(feats, torch.Tensor):
            feats = feats.pooler_output if hasattr(feats, "pooler_output") else feats[0]
        feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        return feats


def file_mb(p: Path) -> float:
    return p.stat().st_size / (1024 * 1024)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default="google/siglip2-base-patch16-224")
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    tmp_dir = out_dir / "_tmp"
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    print(f"[SigLIP2] Loading {args.model_id} ...")
    model = AutoModel.from_pretrained(args.model_id)
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, use_fast=True)
    img_proc = AutoImageProcessor.from_pretrained(args.model_id)
    model.eval()

    # Save original tokenizer.json
    tokenizer.save_pretrained(str(tmp_dir))
    orig_tok_json = tmp_dir / "tokenizer.json"
    pruned_tok_json = out_dir / "tokenizer.json"

    # Compute reference embeddings BEFORE pruning on ZH + EN test sentences
    test_queries = [
        "海边婚礼情侣",
        "穿着白纱的新娘和新郎",
        "黑白宇航员肖像",
        "户外活动人群合影",
        "沙漠沙丘日落风景",
        "小男孩和一条狗",
        "城市港口建筑",
        "交换戒指特写",
        "wedding couple on a beach",
        "black and white astronaut portrait",
        "crowd at an outdoor ceremony",
        "desert sand dunes landscape",
    ]
    # SigLIP 2 convention: lowercase, pad to max_length=64
    max_len = getattr(model.config.text_config, "max_position_embeddings", 64)
    pad_id_orig = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    eos_id_orig = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 1
    print(f"[SigLIP2] max_len={max_len}, pad_id={pad_id_orig}, eos_id={eos_id_orig}")

    orig_enc = tokenizer(
        [q.lower() for q in test_queries],
        padding="max_length",
        truncation=True,
        max_length=max_len,
        return_tensors="pt",
    )
    with torch.no_grad():
        orig_text_feats = TextWrapper(model)(orig_enc["input_ids"]).numpy()

    # Prune tokenizer.json -> ZH + EN
    orig_vocab_size = model.text_model.embeddings.token_embedding.num_embeddings
    kept_old_ids, old_to_new = prune_tokenizer_json(orig_tok_json, pruned_tok_json)
    new_vocab_size = len(kept_old_ids)
    print(f"[SigLIP2] Vocabulary pruned: {orig_vocab_size:,} -> {new_vocab_size:,} ({new_vocab_size/orig_vocab_size*100:.1f}%)")

    # Slice token_embedding weights in PyTorch model
    old_emb = model.text_model.embeddings.token_embedding
    new_emb = nn.Embedding(new_vocab_size, old_emb.embedding_dim)
    with torch.no_grad():
        idx_tensor = torch.tensor(kept_old_ids, dtype=torch.long)
        new_emb.weight.copy_(old_emb.weight[idx_tensor])
    model.text_model.embeddings.token_embedding = new_emb
    model.config.text_config.vocab_size = new_vocab_size

    # Test pruned tokenizer using Rust `tokenizers` library directly!
    pruned_tok = Tokenizer.from_file(str(pruned_tok_json))
    new_pad_id = old_to_new.get(pad_id_orig, 0)
    new_eos_id = old_to_new.get(eos_id_orig, 1)
    pruned_tok.enable_truncation(max_length=max_len)
    pruned_tok.enable_padding(length=max_len, pad_id=new_pad_id, pad_token="<pad>")

    pruned_ids = []
    for q in test_queries:
        ids = pruned_tok.encode(q.lower(), add_special_tokens=True).ids
        # Ensure EOS is present if tokenizer didn't append it automatically
        # Compare against original encoding behavior
        pruned_ids.append(ids)
    pruned_ids_t = torch.tensor(pruned_ids, dtype=torch.long)

    # Check if original tokenizer appended EOS token at end of non-pad tokens
    orig_has_eos = any(eos_id_orig in row.tolist() for row in orig_enc["input_ids"])
    pruned_has_eos = any(new_eos_id in row for row in pruned_ids)
    append_eos = orig_has_eos and not pruned_has_eos
    if append_eos:
        print(f"[SigLIP2] Enabling explicit EOS ({new_eos_id}) append to match original tokenizer")
        fixed_ids = []
        pruned_tok.no_padding()
        for q in test_queries:
            ids = pruned_tok.encode(q.lower(), add_special_tokens=False).ids[: max_len - 1]
            ids = ids + [new_eos_id]
            ids = ids + [new_pad_id] * (max_len - len(ids))
            fixed_ids.append(ids)
        pruned_ids_t = torch.tensor(fixed_ids, dtype=torch.long)

    with torch.no_grad():
        pruned_text_feats = TextWrapper(model)(pruned_ids_t).numpy()

    prune_cos = np.sum(orig_text_feats * pruned_text_feats, axis=-1)
    print(f"[SigLIP2] Pruning fidelity (ZH+EN 12 queries): min_cos={prune_cos.min():.6f}, mean_cos={prune_cos.mean():.6f}")
    if prune_cos.min() < 0.995:
        for q, c in zip(test_queries, prune_cos):
            print(f"   query={q!r} cos={c:.6f}")

    # Determine image size & normalization
    size_cfg = getattr(img_proc, "size", {"height": 224, "width": 224})
    image_size = int(size_cfg.get("height", size_cfg.get("shortest_edge", 224)))
    mean = list(getattr(img_proc, "image_mean", [0.5, 0.5, 0.5]))
    std = list(getattr(img_proc, "image_std", [0.5, 0.5, 0.5]))

    # Export Vision FP32
    vision_fp32 = tmp_dir / "vision_fp32.onnx"
    vision_wrapper = VisionWrapper(model).eval()
    dummy_img = torch.randn(1, 3, image_size, image_size, dtype=torch.float32)
    with torch.no_grad():
        torch.onnx.export(
            vision_wrapper,
            (dummy_img,),
            str(vision_fp32),
            input_names=["pixel_values"],
            output_names=["image_embeds"],
            dynamic_axes={"pixel_values": {0: "batch"}, "image_embeds": {0: "batch"}},
            opset_version=17,
            dynamo=False,
        )
    print(f"[SigLIP2] vision_fp32.onnx: {file_mb(vision_fp32):.2f} MB")

    # Selective INT8 on Vision: exclude first block / head projection if sensitive
    v_model_proto = onnx.load(str(vision_fp32))
    exclude_vision = [
        n.name for n in v_model_proto.graph.node
        if any(k in n.name for k in ["embeddings", "patch_embedding", "head", "layers.0."])
    ]
    vision_out = out_dir / "vision.onnx"
    quantize_dynamic(
        model_input=str(vision_fp32),
        model_output=str(vision_out),
        weight_type=QuantType.QInt8,
        nodes_to_exclude=exclude_vision,
    )
    print(f"[SigLIP2] vision.onnx (selective INT8): {file_mb(vision_out):.2f} MB")

    # Export Pruned Text FP32
    text_fp32 = tmp_dir / "text_fp32.onnx"
    text_wrapper = TextWrapper(model).eval()
    with torch.no_grad():
        torch.onnx.export(
            text_wrapper,
            (pruned_ids_t[:2],),
            str(text_fp32),
            input_names=["input_ids"],
            output_names=["text_embeds"],
            dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "text_embeds": {0: "batch"}},
            opset_version=17,
            dynamo=False,
        )
    print(f"[SigLIP2] text_fp32.onnx (pruned): {file_mb(text_fp32):.2f} MB")

    # Quantize Pruned Text to INT8 dynamic
    # Also quantize MatMul/Gemm; Gather(embedding) can be quantized via FP16 weight storage if still large!
    text_int8 = tmp_dir / "text_int8.onnx"
    quantize_dynamic(
        model_input=str(text_fp32),
        model_output=str(text_int8),
        weight_type=QuantType.QInt8,
    )
    print(f"[SigLIP2] text_int8.onnx (MatMul INT8): {file_mb(text_int8):.2f} MB")

    # Also store the pruned token_embedding table in FP16 with Cast(to=FLOAT) to shrink another ~50% on embedding!
    from onnx import numpy_helper, TensorProto
    tm = onnx.load(str(text_int8))
    new_inits = []
    cast_nodes = []
    for init in tm.graph.initializer:
        if init.data_type == TensorProto.FLOAT:
            arr = numpy_helper.to_array(init)
            if arr.size >= 100_000:  # embedding table
                fp16_name = init.name + "__fp16"
                new_inits.append(numpy_helper.from_array(arr.astype(np.float16), name=fp16_name))
                cast_nodes.append(
                    onnx.helper.make_node("Cast", inputs=[fp16_name], outputs=[init.name], to=TensorProto.FLOAT, name=f"Cast_emb_{len(cast_nodes)}")
                )
                continue
        new_inits.append(init)
    del tm.graph.initializer[:]
    tm.graph.initializer.extend(new_inits)
    if cast_nodes:
        existing = list(tm.graph.node)
        del tm.graph.node[:]
        tm.graph.node.extend(cast_nodes)
        tm.graph.node.extend(existing)
    text_out = out_dir / "text.onnx"
    onnx.save(tm, str(text_out))
    print(f"[SigLIP2] text.onnx (pruned + INT8 + FP16 emb): {file_mb(text_out):.2f} MB")

    # Verify numerical fidelity FP32 vs final compressed ONNX
    v_fp32_sess = ort.InferenceSession(str(vision_fp32), providers=["CPUExecutionProvider"])
    v_cmp_sess = ort.InferenceSession(str(vision_out), providers=["CPUExecutionProvider"])
    test_img_np = np.random.randn(2, 3, image_size, image_size).astype(np.float32)
    v1 = v_fp32_sess.run(None, {"pixel_values": test_img_np})[0]
    v2 = v_cmp_sess.run(None, {"pixel_values": test_img_np})[0]
    v_cos = float(np.mean(np.sum(v1 * v2, axis=-1)))

    t_cmp_sess = ort.InferenceSession(str(text_out), providers=["CPUExecutionProvider"])
    t2 = t_cmp_sess.run(None, {"input_ids": pruned_ids_t.numpy().astype(np.int64)})[0]
    t_cos_vs_orig = float(np.mean(np.sum(orig_text_feats * t2, axis=-1)))
    t_cos_min = float(np.min(np.sum(orig_text_feats * t2, axis=-1)))
    embed_dim = int(v2.shape[-1])
    print(f"[SigLIP2] Final fidelity -> vision_cos={v_cos:.6f}, text_vs_orig_mean={t_cos_vs_orig:.6f} (min={t_cos_min:.6f}), embed_dim={embed_dim}")

    logit_scale = float(model.logit_scale.exp().item()) if hasattr(model, "logit_scale") else 100.0
    logit_bias = float(model.logit_bias.item()) if hasattr(model, "logit_bias") else -12.0

    manifest = {
        "name": "siglip2-base-zh-en-compact",
        "source_model": args.model_id,
        "family": "siglip2",
        "embed_dim": embed_dim,
        "image_size": image_size,
        "resize_mode": "squash",
        "image_mean": mean,
        "image_std": std,
        "vision_onnx": "vision.onnx",
        "text_onnx": "text.onnx",
        "tokenizer_json": "tokenizer.json",
        "max_text_len": max_len,
        "pad_to_max_len": True,
        "pad_token_id": int(new_pad_id),
        "eos_token_id": int(new_eos_id),
        "append_eos": bool(append_eos),
        "lowercase_text": True,
        "text_inputs": ["input_ids"],
        "default_text_threshold": 0.08,
        "default_image_threshold": 0.65,
        "logit_scale": logit_scale,
        "logit_bias": logit_bias,
        "vocab_pruned": {"from": orig_vocab_size, "to": new_vocab_size},
        "fidelity": {
            "vision_cosine": v_cos,
            "text_vs_orig_mean_cosine": t_cos_vs_orig,
            "text_vs_orig_min_cosine": t_cos_min,
        },
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))

    shutil.rmtree(tmp_dir, ignore_errors=True)
    total_mb = sum(file_mb(out_dir / f) for f in ["vision.onnx", "text.onnx", "tokenizer.json"])
    print(f"[SigLIP2] Done in {time.time() - t0:.1f}s | Total bundle size: {total_mb:.2f} MB")


if __name__ == "__main__":
    main()
