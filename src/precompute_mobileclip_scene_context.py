import argparse
import json
import math
import sys
from pathlib import Path

import torch
from PIL import Image


DEFAULT_PROMPTS = [
    "an underwater coral reef scene",
    "an underwater fish scene",
    "an underwater seabed scene",
    "an underwater diver scene",
    "an underwater robot scene",
    "an underwater shipwreck scene",
    "open blue water underwater scene",
    "a turbid underwater scene",
    "an underwater cave scene",
    "an underwater marine vegetation scene",
    "an underwater rock scene",
    "an underwater swimming pool scene",
]


def load_mobileclip(source_dir, model_name, checkpoint, device):
    sys.path.insert(0, str(Path(source_dir).resolve()))
    import mobileclip

    model, _, preprocess = mobileclip.create_model_and_transforms(model_name, pretrained=checkpoint)
    tokenizer = mobileclip.get_tokenizer(model_name)
    model = model.to(device).eval()
    return model, preprocess, tokenizer


def batch_paths(paths, batch_size):
    for start in range(0, len(paths), batch_size):
        yield paths[start : start + batch_size]


def encode_batch(paths, preprocess):
    images = []
    for path in paths:
        image = Image.open(path).convert("RGB")
        images.append(preprocess(image))
    return torch.stack(images, dim=0)


def scene_features(probs):
    max_prob = probs.max(dim=-1, keepdim=True).values
    entropy = -(probs.clamp_min(1e-12) * probs.clamp_min(1e-12).log()).sum(dim=-1, keepdim=True)
    entropy = entropy / math.log(probs.shape[-1])
    return torch.cat([probs, max_prob, entropy], dim=-1)


def main():
    parser = argparse.ArgumentParser(description="Precompute MobileCLIP prompt-probability scene context features.")
    parser.add_argument("--root", default="uic_data")
    parser.add_argument("--splits", nargs="+", default=["uic_train", "uic_val", "uic_test"])
    parser.add_argument("--limit-per-split", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--model-name", default="mobileclip_s1")
    parser.add_argument("--checkpoint", default="third_party/mobileclip/mobileclip_s1.pt")
    parser.add_argument("--source-dir", default="third_party/ml-mobileclip")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--prompts", nargs="+", default=DEFAULT_PROMPTS)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    device = torch.device(args.device)
    model, preprocess, tokenizer = load_mobileclip(args.source_dir, args.model_name, args.checkpoint, device)
    text = tokenizer(args.prompts).to(device)
    with torch.no_grad():
        text_features = model.encode_text(text)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

    root = Path(args.root)
    context = {}
    summary = {}
    feature_names = [f"prompt_prob_{idx:02d}" for idx in range(len(args.prompts))]
    feature_names += ["max_scene_prob", "scene_entropy_norm"]

    autocast = torch.cuda.amp.autocast if device.type == "cuda" else torch.cpu.amp.autocast
    for split in args.splits:
        paths = sorted((root / split).glob("*.jpg"))
        if args.limit_per_split > 0:
            paths = paths[: args.limit_per_split]
        max_probs = []
        entropies = []
        for chunk in batch_paths(paths, args.batch_size):
            images = encode_batch(chunk, preprocess).to(device)
            with torch.no_grad(), autocast():
                image_features = model.encode_image(images)
                image_features = image_features / image_features.norm(dim=-1, keepdim=True)
                probs = (100.0 * image_features @ text_features.T).softmax(dim=-1)
                features = scene_features(probs)
            features_cpu = features.detach().cpu()
            for path, row in zip(chunk, features_cpu.tolist()):
                context[path.name] = [float(value) for value in row]
            max_probs.extend(features_cpu[:, -2].tolist())
            entropies.extend(features_cpu[:, -1].tolist())
        summary[split] = {
            "images": len(paths),
            "avg_max_scene_prob": float(sum(max_probs) / max(len(max_probs), 1)),
            "avg_scene_entropy_norm": float(sum(entropies) / max(len(entropies), 1)),
        }

    payload = {
        "model_name": args.model_name,
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "source_dir": str(Path(args.source_dir).resolve()),
        "prompts": args.prompts,
        "feature_names": feature_names,
        "summary": summary,
        "context": context,
    }
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
