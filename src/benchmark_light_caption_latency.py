import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torchvision import models

try:
    from light_caption_train import ResNet18GRUCaptioner
except ModuleNotFoundError:
    class ResNet18GRUCaptioner(nn.Module):
        def __init__(self, vocab_size, pad_idx, emb_dim=256, hidden_dim=512, degradation_mode="none", context_dim=0):
            super().__init__()
            self.degradation_mode = degradation_mode
            self.context_dim = context_dim
            uses_hidden_degradation = degradation_mode in {"hidden", "token", "token_constant", "token_rgb", "token_patch"}
            uses_token_degradation = degradation_mode in {"token", "token_constant", "token_rgb", "token_patch"}
            degradation_dim = 30 if degradation_mode == "token_patch" else 6
            backbone = models.resnet18(weights=None)
            self.encoder = nn.Sequential(*list(backbone.children())[:-1])
            self.image_proj = nn.Linear(512, hidden_dim)
            if uses_hidden_degradation:
                self.degradation_proj = nn.Sequential(
                    nn.Linear(degradation_dim, hidden_dim),
                    nn.ReLU(inplace=True),
                    nn.Linear(hidden_dim, hidden_dim),
                )
            if uses_token_degradation:
                self.degradation_token_proj = nn.Sequential(
                    nn.Linear(degradation_dim, emb_dim),
                    nn.ReLU(inplace=True),
                    nn.Linear(emb_dim, emb_dim),
                )
            if context_dim > 0:
                self.context_proj = nn.Sequential(
                    nn.Linear(context_dim, hidden_dim),
                    nn.ReLU(inplace=True),
                    nn.Linear(hidden_dim, hidden_dim),
                )
                self.context_token_proj = nn.Sequential(
                    nn.Linear(context_dim, emb_dim),
                    nn.ReLU(inplace=True),
                    nn.Linear(emb_dim, emb_dim),
                )
            decoder_input_dim = emb_dim * (1 + int(uses_token_degradation) + int(context_dim > 0))
            self.embed = nn.Embedding(vocab_size, emb_dim, padding_idx=pad_idx)
            self.decoder = nn.GRU(decoder_input_dim, hidden_dim, batch_first=True)
            self.output = nn.Linear(hidden_dim, vocab_size)

        @staticmethod
        def degradation_features(images):
            mean = images.mean(dim=(2, 3))
            std = images.std(dim=(2, 3))
            luminance = images.mean(dim=1, keepdim=True)
            contrast = luminance.std(dim=(2, 3))
            saturation = (images.max(dim=1).values - images.min(dim=1).values).mean(dim=(1, 2), keepdim=False).unsqueeze(1)
            blue_green = (mean[:, 2:3] + mean[:, 1:2]) * 0.5
            red = mean[:, 0:1]
            color_cast = blue_green - red
            brightness = mean.mean(dim=1, keepdim=True)
            channel_std = std.mean(dim=1, keepdim=True)
            return torch.cat([mean, brightness, contrast, saturation + channel_std + color_cast], dim=1)

        @staticmethod
        def imagenet_denormalize(images):
            mean = images.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
            std = images.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
            return (images * std + mean).clamp(0.0, 1.0)

        @classmethod
        def patch_degradation_features(cls, images):
            _, _, height, width = images.shape
            mid_h = height // 2
            mid_w = width // 2
            patches = [
                images[:, :, :mid_h, :mid_w],
                images[:, :, :mid_h, mid_w:],
                images[:, :, mid_h:, :mid_w],
                images[:, :, mid_h:, mid_w:],
            ]
            return torch.cat([cls.degradation_features(images)] + [cls.degradation_features(patch) for patch in patches], dim=1)

        def forward(self, images, tokens, context=None):
            features = self.encoder(images).flatten(1)
            hidden = self.image_proj(features)
            if self.degradation_mode in {"token_rgb", "token_patch"}:
                degradation_images = self.imagenet_denormalize(images)
            else:
                degradation_images = images
            if self.degradation_mode == "token_patch":
                degradation = self.patch_degradation_features(degradation_images)
            else:
                degradation = self.degradation_features(degradation_images)
            if self.degradation_mode == "token_constant":
                degradation = torch.zeros_like(degradation)
            if self.degradation_mode in {"hidden", "token", "token_constant", "token_rgb", "token_patch"}:
                hidden = hidden + self.degradation_proj(degradation)
            if self.context_dim > 0 and context is not None:
                hidden = hidden + self.context_proj(context)
            hidden = torch.tanh(hidden).unsqueeze(0)
            embedded = self.embed(tokens)
            if self.degradation_mode in {"token", "token_constant", "token_rgb", "token_patch"}:
                degradation_token = self.degradation_token_proj(degradation).unsqueeze(1)
                degradation_token = degradation_token.expand(-1, embedded.shape[1], -1)
                embedded = torch.cat([embedded, degradation_token], dim=-1)
            if self.context_dim > 0 and context is not None:
                context_token = self.context_token_proj(context).unsqueeze(1)
                context_token = context_token.expand(-1, tokens.shape[1], -1)
                embedded = torch.cat([embedded, context_token], dim=-1)
            decoded, _ = self.decoder(embedded, hidden)
            return torch.log_softmax(self.output(decoded), dim=-1)

        def greedy_decode(self, images, bos_idx, eos_idx, max_len, context=None):
            self.eval()
            batch_size = images.shape[0]
            tokens = torch.full((batch_size, 1), bos_idx, dtype=torch.long, device=images.device)
            finished = torch.zeros(batch_size, dtype=torch.bool, device=images.device)
            for _ in range(max_len - 1):
                logits = self(images, tokens, context=context)
                next_token = logits[:, -1].argmax(dim=-1)
                next_token = torch.where(finished, torch.full_like(next_token, eos_idx), next_token)
                tokens = torch.cat([tokens, next_token.unsqueeze(1)], dim=1)
                finished = finished | (next_token == eos_idx)
                if bool(finished.all().item()):
                    break
            return tokens


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


MODEL_TO_MODE = {
    "baseline": "none",
    "degradation_aware": "hidden",
    "degradation_token": "token",
    "degradation_token_constant": "token_constant",
    "degradation_token_patch": "token_patch",
    "degradation_token_rgb": "token_rgb",
    "yolo_object_patch": "token_patch",
    "mobileclip_scene_patch": "token_patch",
    "scene_yolo_object_patch": "token_patch",
}


MODEL_TO_CONTEXT_DIM = {
    "baseline": 0,
    "degradation_aware": 0,
    "degradation_token": 0,
    "degradation_token_constant": 0,
    "degradation_token_patch": 0,
    "degradation_token_rgb": 0,
    "yolo_object_patch": 8,
    "mobileclip_scene_patch": 14,
    "scene_yolo_object_patch": 22,
}


def elapsed_ms(device, start_time, start_event, end_event):
    if device.type == "cuda":
        torch.cuda.synchronize()
        return float(start_event.elapsed_time(end_event))
    return float((time.perf_counter() - start_time) * 1000.0)


def benchmark_block(device, warmup, repeat, fn):
    with torch.no_grad():
        for _ in range(warmup):
            fn()
        if device.type == "cuda":
            torch.cuda.synchronize()
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            start_time = None
            start_event.record()
            for _ in range(repeat):
                fn()
            end_event.record()
            total_ms = elapsed_ms(device, start_time, start_event, end_event)
        else:
            start_time = time.perf_counter()
            for _ in range(repeat):
                fn()
            total_ms = elapsed_ms(device, start_time, None, None)
    return total_ms / max(repeat, 1)


def main():
    parser = argparse.ArgumentParser(description="Latency benchmark for lightweight UICD caption variants.")
    parser.add_argument("--models", nargs="+", choices=sorted(MODEL_TO_MODE), default=sorted(MODEL_TO_MODE))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--seq-len", type=int, default=20)
    parser.add_argument("--vocab-size", type=int, default=686)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repeat", type=int, default=80)
    parser.add_argument("--seed", type=int, default=115201)
    parser.add_argument("--log", default="")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    images = torch.randn(args.batch_size, 3, args.image_size, args.image_size, device=device)
    tokens = torch.randint(4, args.vocab_size, (args.batch_size, args.seq_len), device=device)
    tokens[:, 0] = 1
    bos_idx = 1
    eos_idx = 2

    results = {
        "device": str(device),
        "cuda_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "",
        "batch_size": args.batch_size,
        "image_size": args.image_size,
        "seq_len": args.seq_len,
        "vocab_size": args.vocab_size,
        "warmup": args.warmup,
        "repeat": args.repeat,
        "models": [],
    }

    for model_name in args.models:
        context_dim = MODEL_TO_CONTEXT_DIM[model_name]
        model = ResNet18GRUCaptioner(
            vocab_size=args.vocab_size,
            pad_idx=0,
            degradation_mode=MODEL_TO_MODE[model_name],
            context_dim=context_dim,
        ).to(device)
        model.eval()
        context = torch.randn(args.batch_size, context_dim, device=device) if context_dim > 0 else None

        forward_ms = benchmark_block(
            device,
            args.warmup,
            args.repeat,
            lambda: model(images, tokens[:, :-1], context=context),
        )
        decode_ms = benchmark_block(
            device,
            args.warmup,
            args.repeat,
            lambda: model.greedy_decode(images, bos_idx, eos_idx, args.seq_len, context=context),
        )
        result = {
            "model": model_name,
            "context_dim": context_dim,
            "parameters": count_parameters(model),
            "teacher_forcing_ms_per_batch": forward_ms,
            "teacher_forcing_ms_per_image": forward_ms / args.batch_size,
            "teacher_forcing_fps": args.batch_size * 1000.0 / forward_ms,
            "greedy_decode_ms_per_batch": decode_ms,
            "greedy_decode_ms_per_image": decode_ms / args.batch_size,
            "greedy_decode_fps": args.batch_size * 1000.0 / decode_ms,
        }
        results["models"].append(result)
        print(json.dumps(result, indent=2), flush=True)

    if args.log:
        path = Path(args.log)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
