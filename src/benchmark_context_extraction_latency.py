import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
from PIL import Image
from ultralytics import YOLO

from precompute_mobileclip_scene_context import DEFAULT_PROMPTS, batch_paths, encode_batch, load_mobileclip


def cuda_sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def percentile(values, q):
    if not values:
        return 0.0
    values = sorted(values)
    pos = (len(values) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(values[lo])
    return float(values[lo] * (hi - pos) + values[hi] * (pos - lo))


def summarize_ms(name, per_image_ms, count, total_s, extra=None):
    extra = extra or {}
    return {
        "name": name,
        "images": int(count),
        "total_s": float(total_s),
        "ms_per_image_mean": float(sum(per_image_ms) / max(len(per_image_ms), 1)),
        "ms_per_image_p50": percentile(per_image_ms, 0.50),
        "ms_per_image_p90": percentile(per_image_ms, 0.90),
        "fps": float(count / max(total_s, 1e-9)),
        **extra,
    }


def benchmark_mobileclip(paths, args, device):
    model, preprocess, tokenizer = load_mobileclip(args.source_dir, args.model_name, args.checkpoint, device)
    text = tokenizer(DEFAULT_PROMPTS).to(device)
    with torch.no_grad():
        text_features = model.encode_text(text)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

    autocast = torch.cuda.amp.autocast if device.type == "cuda" else torch.cpu.amp.autocast
    batches = list(batch_paths(paths, args.batch_size))

    with torch.no_grad():
        for chunk in batches[: args.warmup_batches]:
            images = encode_batch(chunk, preprocess).to(device)
            with autocast():
                image_features = model.encode_image(images)
                image_features = image_features / image_features.norm(dim=-1, keepdim=True)
                _ = (100.0 * image_features @ text_features.T).softmax(dim=-1)
        cuda_sync(device)

        per_image_ms = []
        total_count = 0
        start = time.perf_counter()
        for chunk in batches:
            batch_start = time.perf_counter()
            images = encode_batch(chunk, preprocess).to(device)
            with autocast():
                image_features = model.encode_image(images)
                image_features = image_features / image_features.norm(dim=-1, keepdim=True)
                _ = (100.0 * image_features @ text_features.T).softmax(dim=-1)
            cuda_sync(device)
            elapsed_ms = (time.perf_counter() - batch_start) * 1000.0
            per_image_ms.extend([elapsed_ms / len(chunk)] * len(chunk))
            total_count += len(chunk)
        total_s = time.perf_counter() - start

    return summarize_ms(
        "MobileCLIP-S1 scene context",
        per_image_ms,
        total_count,
        total_s,
        {"batch_size": args.batch_size, "prompts": len(DEFAULT_PROMPTS)},
    )


def benchmark_yolo(paths, args, device):
    model = YOLO(args.yolo_weight)
    for path in paths[: args.warmup_images]:
        _ = model(str(path), imgsz=args.yolo_imgsz, conf=args.conf, verbose=False)[0]
    cuda_sync(device)

    per_image_ms = []
    box_counts = []
    start = time.perf_counter()
    for path in paths:
        item_start = time.perf_counter()
        result = model(str(path), imgsz=args.yolo_imgsz, conf=args.conf, verbose=False)[0]
        cuda_sync(device)
        per_image_ms.append((time.perf_counter() - item_start) * 1000.0)
        box_counts.append(int(len(result.boxes)))
    total_s = time.perf_counter() - start
    return summarize_ms(
        "YOLOv11n objectness context",
        per_image_ms,
        len(paths),
        total_s,
        {
            "imgsz": args.yolo_imgsz,
            "conf": args.conf,
            "images_with_boxes": int(sum(c > 0 for c in box_counts)),
            "avg_boxes": float(sum(box_counts) / max(len(box_counts), 1)),
        },
    )


def write_markdown(payload, path):
    rows = []
    rows.append("# Context Extraction Latency")
    rows.append("")
    rows.append(f"- Device: `{payload['device']}`")
    rows.append(f"- CUDA device: `{payload['cuda_name']}`")
    rows.append(f"- Split: `{payload['split']}`")
    rows.append(f"- Images: `{payload['limit_images']}`")
    rows.append(f"- Root: `{payload['image_root']}`")
    rows.append("")
    rows.append("| Context extractor | Images | Mean ms/img | P50 ms/img | P90 ms/img | FPS | Notes |")
    rows.append("|---|---:|---:|---:|---:|---:|---|")
    for result in payload["results"]:
        notes = []
        if "batch_size" in result:
            notes.append(f"batch={result['batch_size']}, prompts={result['prompts']}")
        if "imgsz" in result:
            notes.append(
                f"imgsz={result['imgsz']}, conf={result['conf']}, with boxes={result['images_with_boxes']}, avg boxes={result['avg_boxes']:.2f}"
            )
        rows.append(
            "| {name} | {images} | {mean:.2f} | {p50:.2f} | {p90:.2f} | {fps:.2f} | {notes} |".format(
                name=result["name"],
                images=result["images"],
                mean=result["ms_per_image_mean"],
                p50=result["ms_per_image_p50"],
                p90=result["ms_per_image_p90"],
                fps=result["fps"],
                notes="; ".join(notes),
            )
        )
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Benchmark MobileCLIP and YOLO context extraction latency.")
    parser.add_argument("--root", default="uic_data")
    parser.add_argument("--split", default="uic_val")
    parser.add_argument("--limit-images", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--warmup-batches", type=int, default=1)
    parser.add_argument("--warmup-images", type=int, default=8)
    parser.add_argument("--model-name", default="mobileclip_s1")
    parser.add_argument("--checkpoint", default="third_party/mobileclip/mobileclip_s1.pt")
    parser.add_argument("--source-dir", default="third_party/ml-mobileclip")
    parser.add_argument("--yolo-weight", default="yolo11n.pt")
    parser.add_argument("--yolo-imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.15)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--out-md", required=True)
    args = parser.parse_args()

    device = torch.device(args.device)
    paths = sorted((Path(args.root) / args.split).glob("*.jpg"))
    if args.limit_images > 0:
        paths = paths[: args.limit_images]
    if not paths:
        raise RuntimeError(f"No images found under {Path(args.root) / args.split}")

    sys.path.insert(0, str(Path(args.source_dir).resolve()))
    payload = {
        "device": str(device),
        "cuda_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "",
        "image_root": str((Path(args.root) / args.split).resolve()),
        "split": args.split,
        "limit_images": len(paths),
        "results": [
            benchmark_mobileclip(paths, args, device),
            benchmark_yolo(paths, args, device),
        ],
    }

    out_json = Path(args.out_json)
    out_md = Path(args.out_md)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_markdown(payload, out_md)
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
