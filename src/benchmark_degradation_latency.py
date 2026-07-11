import argparse
import json
import math
import time
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from light_caption_train import ResNet18GRUCaptioner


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


def cuda_sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def load_image(path, preprocess):
    image = Image.open(path).convert("RGB")
    return preprocess(image)


def benchmark(paths, preprocess, device, batch_size, warmup_batches):
    batches = [paths[i : i + batch_size] for i in range(0, len(paths), batch_size)]
    for chunk in batches[:warmup_batches]:
        images = torch.stack([load_image(path, preprocess) for path in chunk]).to(device)
        _ = ResNet18GRUCaptioner.patch_degradation_features(images)
    cuda_sync(device)

    per_image_ms = []
    total_count = 0
    start = time.perf_counter()
    with torch.no_grad():
        for chunk in batches:
            batch_start = time.perf_counter()
            images = torch.stack([load_image(path, preprocess) for path in chunk]).to(device)
            features = ResNet18GRUCaptioner.patch_degradation_features(images)
            cuda_sync(device)
            elapsed_ms = (time.perf_counter() - batch_start) * 1000.0
            per_image_ms.extend([elapsed_ms / len(chunk)] * len(chunk))
            total_count += len(chunk)
            if features.shape[1] != 30:
                raise RuntimeError(f"Expected 30-D patch degradation features, got {features.shape[1]}")
    total_s = time.perf_counter() - start
    return {
        "images": int(total_count),
        "total_s": float(total_s),
        "ms_per_image_mean": float(sum(per_image_ms) / max(len(per_image_ms), 1)),
        "ms_per_image_p50": percentile(per_image_ms, 0.50),
        "ms_per_image_p90": percentile(per_image_ms, 0.90),
        "fps": float(total_count / max(total_s, 1e-9)),
        "batch_size": int(batch_size),
    }


def write_markdown(payload, path):
    rows = [
        "# Regional Degradation Extraction Latency",
        "",
        f"- Device: `{payload['device']}`",
        f"- CUDA device: `{payload['cuda_name']}`",
        f"- Split: `{payload['split']}`",
        f"- Images: `{payload['limit_images']}`",
        f"- Root: `{payload['image_root']}`",
        f"- Feature: `{payload['feature']}`",
        "",
        "| Extractor | Images | Mean ms/img | P50 ms/img | P90 ms/img | FPS | Notes |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for result in payload["results"]:
        rows.append(
            "| {name} | {images} | {mean:.3f} | {p50:.3f} | {p90:.3f} | {fps:.2f} | batch={batch_size} |".format(
                name=result["name"],
                images=result["images"],
                mean=result["ms_per_image_mean"],
                p50=result["ms_per_image_p50"],
                p90=result["ms_per_image_p90"],
                fps=result["fps"],
                batch_size=result["batch_size"],
            )
        )
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Benchmark regional degradation feature extraction latency.")
    parser.add_argument("--root", default="uic_data")
    parser.add_argument("--split", default="uic_val")
    parser.add_argument("--limit-images", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--warmup-batches", type=int, default=1)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--out-md", required=True)
    args = parser.parse_args()

    paths = sorted((Path(args.root) / args.split).glob("*.jpg"))
    if args.limit_images > 0:
        paths = paths[: args.limit_images]
    if not paths:
        raise RuntimeError(f"No images found under {Path(args.root) / args.split}")

    preprocess = transforms.Compose([
        transforms.Resize((args.image_size, args.image_size)),
        transforms.ToTensor(),
    ])

    results = []
    for device_name in ["cpu", "cuda"]:
        if device_name == "cuda" and not torch.cuda.is_available():
            continue
        device = torch.device(device_name)
        summary = benchmark(paths, preprocess, device, args.batch_size, args.warmup_batches)
        summary["name"] = f"Regional degradation token ({device_name.upper()})"
        results.append(summary)

    payload = {
        "device": "cpu+cuda" if torch.cuda.is_available() else "cpu",
        "cuda_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "",
        "image_root": str((Path(args.root) / args.split).resolve()),
        "split": args.split,
        "limit_images": len(paths),
        "feature": "30-D global + 2x2 regional RGB/brightness/contrast/color-cast statistics",
        "results": results,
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
