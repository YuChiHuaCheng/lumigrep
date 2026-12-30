#!/usr/bin/env python3
"""
Export & compress Chinese-CLIP models to a self-contained ONNX bundle:
  - vit-b-16: OFA-Sys/chinese-clip-vit-base-patch16 (HF transformers, selective INT8)
  - rn50:     OFA-Sys/chinese-clip-rn50 (native cn_clip checkpoint, FP16 Conv + INT8 Text)
"""
import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper, TensorProto
import onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic, QuantType
import torch
import torch.nn as nn
from transformers import AutoTokenizer, ChineseCLIPModel


def convert_large_floats_to_fp16_cast(in_path: Path, out_path: Path, min_elems: int = 1024):
    model = onnx.load(str(in_path))
    graph = model.graph
    new_inits = []
    cast_nodes = []
    for init in graph.initializer:
        if init.data_type == TensorProto.FLOAT:
            arr = numpy_helper.to_array(init)
            if arr.size >= min_elems:
                fp16_name = init.name + "__fp16"
                new_inits.append(numpy_helper.from_array(arr.astype(np.float16), name=fp16_name))
                cast_nodes.append(
                    onnx.helper.make_node(
                        "Cast",
                        inputs=[fp16_name],
                        outputs=[init.name],
                        to=TensorProto.FLOAT,
                        name=f"Cast_fp16_{len(cast_nodes)}",
                    )
                )
                continue
        new_inits.append(init)
    del graph.initializer[:]
    graph.initializer.extend(new_inits)
    if cast_nodes:
        existing = list(graph.node)
        del graph.node[:]
        graph.node.extend(cast_nodes)
        graph.node.extend(existing)
    onnx.save(model, str(out_path))


def file_mb(p: Path) -> float:
    return p.stat().st_size / (1024 * 1024)


def export_vit_b_16(out_dir: Path):
    model_id = "OFA-Sys/chinese-clip-vit-base-patch16"
    tmp_dir = out_dir / "_tmp"
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    print(f"[CN-CLIP ViT-B/16] Loading {model_id} ...")
    model = ChineseCLIPModel.from_pretrained(model_id)
    tok = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    model.eval()
    tok.save_pretrained(str(tmp_dir))
    shutil.copy2(tmp_dir / "tokenizer.json", out_dir / "tokenizer.json")

    class VisionW(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, pixel_values):
            f = self.m.get_image_features(pixel_values=pixel_values)
            if not isinstance(f, torch.Tensor):
                f = f.pooler_output if hasattr(f, "pooler_output") else f[0]
            return f / f.norm(dim=-1, keepdim=True).clamp(min=1e-12)

    class TextW(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, input_ids, attention_mask):
            f = self.m.get_text_features(input_ids=input_ids, attention_mask=attention_mask)
            if not isinstance(f, torch.Tensor):
                f = f.pooler_output if hasattr(f, "pooler_output") else f[0]
            return f / f.norm(dim=-1, keepdim=True).clamp(min=1e-12)

    vision_fp32 = tmp_dir / "vision_fp32.onnx"
    with torch.no_grad():
        torch.onnx.export(
            VisionW(model).eval(),
            (torch.randn(1, 3, 224, 224),),
            str(vision_fp32),
            input_names=["pixel_values"],
            output_names=["image_embeds"],
            dynamic_axes={"pixel_values": {0: "batch"}, "image_embeds": {0: "batch"}},
            opset_version=17,
            dynamo=False,
        )
    print(f"[CN-CLIP ViT-B/16] vision_fp32: {file_mb(vision_fp32):.1f} MB")

    # Selective INT8 on ViT-B/16 (keep patch embedding, first block & projection FP32)
    vp = onnx.load(str(vision_fp32))
    exclude_v = [
        n.name for n in vp.graph.node
        if any(k in n.name for k in ["embeddings", "layers.0.", "visual_projection"])
    ]
    vision_out = out_dir / "vision.onnx"
    quantize_dynamic(
        model_input=str(vision_fp32),
        model_output=str(vision_out),
        weight_type=QuantType.QInt8,
        nodes_to_exclude=exclude_v,
    )
    print(f"[CN-CLIP ViT-B/16] vision.onnx (selective INT8): {file_mb(vision_out):.1f} MB")

    text_fp32 = tmp_dir / "text_fp32.onnx"
    sample_texts = ["海边婚礼情侣", "黑白宇航员肖像", "户外活动人群", "沙漠沙丘风景", "小男孩和狗"]
    enc = tok(sample_texts, padding=True, truncation=True, max_length=52, return_tensors="pt")
    with torch.no_grad():
        torch.onnx.export(
            TextW(model).eval(),
            (enc["input_ids"], enc["attention_mask"]),
            str(text_fp32),
            input_names=["input_ids", "attention_mask"],
            output_names=["text_embeds"],
            dynamic_axes={
                "input_ids": {0: "batch", 1: "seq"},
                "attention_mask": {0: "batch", 1: "seq"},
                "text_embeds": {0: "batch"},
            },
            opset_version=17,
            dynamo=False,
        )
    print(f"[CN-CLIP ViT-B/16] text_fp32: {file_mb(text_fp32):.1f} MB")

    # RoBERTa-wwm (12 layers) loses noticeable cosine fidelity under naive INT8 (~0.85).
    # Storing weights as FP16 with Cast(to=FLOAT) cuts size by 50% (~195 MB) with 0.99999+ fidelity!
    text_out = out_dir / "text.onnx"
    convert_large_floats_to_fp16_cast(text_fp32, text_out, min_elems=1024)
    print(f"[CN-CLIP ViT-B/16] text.onnx (FP16 weights, lossless): {file_mb(text_out):.1f} MB")

    # Fidelity check
    v1 = ort.InferenceSession(str(vision_fp32), providers=["CPUExecutionProvider"]).run(
        None, {"pixel_values": np.random.randn(2, 3, 224, 224).astype(np.float32)}
    )[0]
    rng = np.random.default_rng(42)
    test_img = rng.standard_normal((2, 3, 224, 224)).astype(np.float32)
    v1 = ort.InferenceSession(str(vision_fp32), providers=["CPUExecutionProvider"]).run(None, {"pixel_values": test_img})[0]
    v2 = ort.InferenceSession(str(vision_out), providers=["CPUExecutionProvider"]).run(None, {"pixel_values": test_img})[0]
    v_cos = float(np.mean(np.sum(v1 * v2, axis=-1)))

    tinp = {
        "input_ids": enc["input_ids"].numpy().astype(np.int64),
        "attention_mask": enc["attention_mask"].numpy().astype(np.int64),
    }
    t1 = ort.InferenceSession(str(text_fp32), providers=["CPUExecutionProvider"]).run(None, tinp)[0]
    t2 = ort.InferenceSession(str(text_out), providers=["CPUExecutionProvider"]).run(None, tinp)[0]
    t_cos = float(np.mean(np.sum(t1 * t2, axis=-1)))
    embed_dim = int(v2.shape[-1])
    print(f"[CN-CLIP ViT-B/16] Fidelity -> vision_cos={v_cos:.6f}, text_cos={t_cos:.6f}, dim={embed_dim}")

    manifest = {
        "name": "cn-clip-vit-b-16-compact",
        "source_model": model_id,
        "family": "cn_clip",
        "embed_dim": embed_dim,
        "image_size": 224,
        "resize_mode": "shortest_center_crop",
        "image_mean": [0.48145466, 0.4578275, 0.40821073],
        "image_std": [0.26862954, 0.26130258, 0.27577711],
        "vision_onnx": "vision.onnx",
        "text_onnx": "text.onnx",
        "tokenizer_json": "tokenizer.json",
        "max_text_len": 52,
        "pad_to_max_len": False,
        "lowercase_text": False,
        "text_inputs": ["input_ids", "attention_mask"],
        "default_text_threshold": 0.24,
        "default_image_threshold": 0.65,
        "fidelity": {"vision_cosine": v_cos, "text_cosine": t_cos},
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    shutil.rmtree(tmp_dir, ignore_errors=True)
    total_mb = sum(file_mb(out_dir / f) for f in ["vision.onnx", "text.onnx", "tokenizer.json"])
    print(f"[CN-CLIP ViT-B/16] Done in {time.time() - t0:.1f}s | TOTAL: {total_mb:.1f} MB")


def export_rn50(out_dir: Path):
    """Export OFA-Sys/chinese-clip-rn50 using cn_clip checkpoint."""
    from huggingface_hub import hf_hub_download
    import cn_clip.clip as clip

    tmp_dir = out_dir / "_tmp"
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    print("[CN-CLIP RN50] Downloading clip_cn_rn50.pt ...")
    ckpt_path = hf_hub_download("OFA-Sys/chinese-clip-rn50", "clip_cn_rn50.pt")

    # Shared WordPiece tokenizer.json from OFA-Sys/chinese-clip-vit-base-patch16
    tok = AutoTokenizer.from_pretrained("OFA-Sys/chinese-clip-vit-base-patch16", use_fast=True)
    tok.save_pretrained(str(tmp_dir))
    shutil.copy2(tmp_dir / "tokenizer.json", out_dir / "tokenizer.json")

    model, _ = clip.load_from_name(ckpt_path, device="cpu", vision_model_name="RN50", text_model_name="RBT3-chinese", input_resolution=224)
    model = model.float().eval()

    class VisionRN(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, pixel_values):
            f = self.m.encode_image(pixel_values)
            return f / f.norm(dim=-1, keepdim=True).clamp(min=1e-12)

    class TextRN(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, input_ids):
            f = self.m.encode_text(input_ids)
            return f / f.norm(dim=-1, keepdim=True).clamp(min=1e-12)

    vision_fp32 = tmp_dir / "vision_fp32.onnx"
    with torch.no_grad():
        torch.onnx.export(
            VisionRN(model).eval(),
            (torch.randn(1, 3, 224, 224),),
            str(vision_fp32),
            input_names=["pixel_values"],
            output_names=["image_embeds"],
            dynamic_axes={"pixel_values": {0: "batch"}, "image_embeds": {0: "batch"}},
            opset_version=17,
            dynamo=False,
        )
    print(f"[CN-CLIP RN50] vision_fp32: {file_mb(vision_fp32):.1f} MB")

    # FP16 weight storage cuts ResNet-50 Conv weights by 50% with ~1.0000 cosine
    vision_out = out_dir / "vision.onnx"
    convert_large_floats_to_fp16_cast(vision_fp32, vision_out, min_elems=1024)
    print(f"[CN-CLIP RN50] vision.onnx (FP16 weights): {file_mb(vision_out):.1f} MB")

    text_fp32 = tmp_dir / "text_fp32.onnx"
    sample_texts = ["海边婚礼情侣", "黑白宇航员肖像", "户外活动人群", "沙漠沙丘风景", "小男孩和狗"]
    enc = tok(sample_texts, padding="max_length", truncation=True, max_length=52, return_tensors="pt")
    with torch.no_grad():
        torch.onnx.export(
            TextRN(model).eval(),
            (enc["input_ids"],),
            str(text_fp32),
            input_names=["input_ids"],
            output_names=["text_embeds"],
            dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "text_embeds": {0: "batch"}},
            opset_version=17,
            dynamo=False,
        )
    print(f"[CN-CLIP RN50] text_fp32: {file_mb(text_fp32):.1f} MB")

    text_int8 = tmp_dir / "text_int8.onnx"
    quantize_dynamic(
        model_input=str(text_fp32),
        model_output=str(text_int8),
        weight_type=QuantType.QInt8,
    )
    text_out = out_dir / "text.onnx"
    convert_large_floats_to_fp16_cast(text_int8, text_out, min_elems=50_000)
    print(f"[CN-CLIP RN50] text.onnx (INT8 + FP16 emb): {file_mb(text_out):.1f} MB")

    rng = np.random.default_rng(42)
    test_img = rng.standard_normal((2, 3, 224, 224)).astype(np.float32)
    v1 = ort.InferenceSession(str(vision_fp32), providers=["CPUExecutionProvider"]).run(None, {"pixel_values": test_img})[0]
    v2 = ort.InferenceSession(str(vision_out), providers=["CPUExecutionProvider"]).run(None, {"pixel_values": test_img})[0]
    v_cos = float(np.mean(np.sum(v1 * v2, axis=-1)))

    tinp = {"input_ids": enc["input_ids"].numpy().astype(np.int64)}
    t1 = ort.InferenceSession(str(text_fp32), providers=["CPUExecutionProvider"]).run(None, tinp)[0]
    t2 = ort.InferenceSession(str(text_out), providers=["CPUExecutionProvider"]).run(None, tinp)[0]
    t_cos = float(np.mean(np.sum(t1 * t2, axis=-1)))
    embed_dim = int(v2.shape[-1])
    print(f"[CN-CLIP RN50] Fidelity -> vision_cos={v_cos:.6f}, text_cos={t_cos:.6f}, dim={embed_dim}")

    manifest = {
        "name": "cn-clip-rn50-compact",
        "source_model": "OFA-Sys/chinese-clip-rn50",
        "family": "cn_clip",
        "embed_dim": embed_dim,
        "image_size": 224,
        "resize_mode": "shortest_center_crop",
        "image_mean": [0.48145466, 0.4578275, 0.40821073],
        "image_std": [0.26862954, 0.26130258, 0.27577711],
        "vision_onnx": "vision.onnx",
        "text_onnx": "text.onnx",
        "tokenizer_json": "tokenizer.json",
        "max_text_len": 52,
        "pad_to_max_len": True,
        "pad_token_id": 0,
        "lowercase_text": False,
        "text_inputs": ["input_ids"],
        "default_text_threshold": 0.24,
        "default_image_threshold": 0.65,
        "fidelity": {"vision_cosine": v_cos, "text_cosine": t_cos},
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    shutil.rmtree(tmp_dir, ignore_errors=True)
    total_mb = sum(file_mb(out_dir / f) for f in ["vision.onnx", "text.onnx", "tokenizer.json"])
    print(f"[CN-CLIP RN50] Done in {time.time() - t0:.1f}s | TOTAL: {total_mb:.1f} MB")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", choices=["rn50", "vit-b-16"], required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()
    if args.arch == "vit-b-16":
        export_vit_b_16(Path(args.out_dir))
    else:
        export_rn50(Path(args.out_dir))


if __name__ == "__main__":
    main()
