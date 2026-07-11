import argparse
import json
import random
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch import nn

from models.uicnet import Transformer, TransformerDecoderLayer, encoders


class TinyBackbone(nn.Module):
    def forward(self, images):
        batch = images.shape[0]
        mean = images.mean(dim=(2, 3), keepdim=True)
        base = mean.repeat(1, 683, 7, 7)[:, :2048]
        if base.shape[1] < 2048:
            pad = torch.zeros(batch, 2048 - base.shape[1], 7, 7, device=images.device)
            base = torch.cat([base, pad], dim=1)
        return base


def patch_cuda_for_cpu(device):
    old_cuda = torch.Tensor.cuda
    if device.type == "cpu":
        torch.Tensor.cuda = lambda self, *args, **kwargs: self
    return old_cuda


def make_boxes(image_ids, path):
    boxes = {image_id: {"box": [([1, 3], [1, 3]), ([4, 7], [4, 7])]} for image_id in image_ids}
    Path(path).write_text(json.dumps(boxes), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Synthetic training smoke test for UICM-SOFF.")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=115201)
    parser.add_argument("--log", type=str, default="")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    image_ids = [f"uic_img{i:06d}.jpg" for i in range(args.batch_size)]
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        box_path = f.name
    make_boxes(image_ids, box_path)

    old_cuda = patch_cuda_for_cpu(device)
    try:
        vocab_size = 18
        pad_idx = 0
        bos_idx = 1
        eos_idx = 2
        model = Transformer(
            bos_idx,
            TinyBackbone(),
            encoders.Grid_Align_Dimension_reduction(
                file_saf_path=box_path,
                normalize_input=True,
                number_of_objects_threshold=2,
            ),
            encoders.Dual_Branch_Cross_Fusion(N=1, padding_idx=0, d_model=512),
            TransformerDecoderLayer(vocab_size, 16, 1, pad_idx, d_model=512),
        ).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
        loss_fn = nn.NLLLoss(ignore_index=pad_idx)

        images = torch.linspace(0, 1, args.batch_size * 3 * 224 * 224, device=device)
        images = images.view(args.batch_size, 3, 224, 224)
        token_rows = []
        for i in range(args.batch_size):
            token_rows.append([bos_idx, 3 + i % 5, 8 + i % 5, eos_idx, pad_idx])
        seq = torch.tensor(token_rows, dtype=torch.long, device=device)

        history = []
        for step in range(1, args.steps + 1):
            model.train()
            out = model(mode="xe", img_id=(images, image_ids), seq=seq)
            target = seq[:, 1:].contiguous()
            loss = loss_fn(out[:, :-1, :].contiguous().view(-1, vocab_size), target.view(-1))
            optimizer.zero_grad()
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            record = {
                "step": step,
                "loss": float(loss.item()),
                "grad_norm": float(grad_norm),
            }
            history.append(record)
            print(record)
    finally:
        torch.Tensor.cuda = old_cuda

    summary = {
        "device": str(device),
        "seed": args.seed,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "initial_loss": history[0]["loss"],
        "final_loss": history[-1]["loss"],
        "loss_delta": history[0]["loss"] - history[-1]["loss"],
        "history": history,
    }
    print("SUMMARY", json.dumps(summary, indent=2))
    if args.log:
        Path(args.log).parent.mkdir(parents=True, exist_ok=True)
        Path(args.log).write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
