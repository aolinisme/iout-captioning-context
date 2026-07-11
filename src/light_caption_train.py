import argparse
import json
import random
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torchvision import models

from data import DataLoader, ImageField, RawField, TextField, UIC
from evaluation import compute_scores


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


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def image_name_from_id(image_id):
    if isinstance(image_id, bytes):
        image_id = image_id.decode("utf-8")
    return str(image_id).replace("\\", "/").split("/")[-1]


def load_context(path):
    if not path:
        return None, 0
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    context = data.get("context", data)
    first = next(iter(context.values())) if context else []
    return context, len(first)


def context_tensor(image_ids, context_lookup, context_dim, device):
    if not context_lookup or context_dim <= 0:
        return None
    rows = []
    for image_id in image_ids:
        rows.append(context_lookup.get(image_name_from_id(image_id), [0.0] * context_dim))
    return torch.tensor(rows, dtype=torch.float32, device=device)


def evaluate_loss(model, loader, loss_fn, device, max_batches, context_lookup=None, context_dim=0):
    model.eval()
    total_loss = 0.0
    seen = 0
    with torch.no_grad():
        for batch_idx, (images, image_ids, captions) in enumerate(loader, start=1):
            images = images.to(device)
            captions = captions.to(device)
            context = context_tensor(image_ids, context_lookup, context_dim, device)
            logits = model(images, captions[:, :-1], context=context)
            target = captions[:, 1:].contiguous()
            loss = loss_fn(logits.reshape(-1, logits.shape[-1]), target.reshape(-1))
            total_loss += float(loss.item())
            seen += 1
            if max_batches > 0 and batch_idx >= max_batches:
                break
    model.train()
    mean_loss = total_loss / max(seen, 1)
    return {
        "loss": mean_loss,
        "perplexity": float(np.exp(min(mean_loss, 20))),
        "batches": seen,
    }


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def ngram_counts(tokens, n):
    return Counter(tuple(tokens[i:i + n]) for i in range(max(len(tokens) - n + 1, 0)))


def bleu_n(references, candidate, n):
    cand_counts = ngram_counts(candidate, n)
    if not cand_counts:
        return 0.0
    max_ref_counts = Counter()
    for ref in references:
        max_ref_counts |= ngram_counts(ref, n)
    overlap = sum(min(count, max_ref_counts[ngram]) for ngram, count in cand_counts.items())
    return overlap / max(sum(cand_counts.values()), 1)


def tokens_from_decoded(text):
    return [tok for tok in text.replace("<bos>", "").replace("<eos>", "").split() if tok]


def clean_decoded(text):
    return " ".join(tokens_from_decoded(text))


def degradation_summary(images):
    rgb = ResNet18GRUCaptioner.imagenet_denormalize(images)
    features = ResNet18GRUCaptioner.degradation_features(rgb)
    names = ["red_mean", "green_mean", "blue_mean", "brightness", "contrast", "degradation_mix"]
    return [
        {name: float(value) for name, value in zip(names, row)}
        for row in features.detach().cpu().tolist()
    ]


def evaluate_generation(model, loader, text_field, device, max_batches, max_len, official_metrics=False, context_lookup=None, context_dim=0):
    model.eval()
    bleu1 = []
    bleu2 = []
    samples = []
    predictions = []
    references = []
    degradation = []
    bos_idx = text_field.vocab.stoi["<bos>"]
    eos_idx = text_field.vocab.stoi["<eos>"]
    with torch.no_grad():
        for batch_idx, (images_list, caps_gt) in enumerate(loader, start=1):
            images = images_list[0].to(device)
            image_ids = images_list[1] if len(images_list) > 1 else [str(i) for i in range(images.shape[0])]
            context = context_tensor(image_ids, context_lookup, context_dim, device)
            generated = model.greedy_decode(images, bos_idx, eos_idx, max_len, context=context)
            decoded = text_field.decode(generated)
            degradation_stats = degradation_summary(images)
            for pred, refs, stats in zip(decoded, caps_gt, degradation_stats):
                clean_pred = clean_decoded(pred)
                clean_refs = [clean_decoded(ref) for ref in refs]
                pred_tokens = clean_pred.split()
                ref_tokens = [ref.split() for ref in clean_refs]
                bleu1.append(bleu_n(ref_tokens, pred_tokens, 1))
                bleu2.append(bleu_n(ref_tokens, pred_tokens, 2))
                predictions.append(clean_pred)
                references.append(clean_refs)
                degradation.append(stats)
                if len(samples) < 5:
                    samples.append({
                        "prediction": clean_pred,
                        "references": clean_refs[:5],
                        "degradation": stats,
                    })
            if max_batches >= 0 and batch_idx >= max_batches:
                break
    coco_metrics = compute_scores(references, predictions) if official_metrics else None
    model.train()
    return {
        "bleu1": float(np.mean(bleu1)) if bleu1 else 0.0,
        "bleu2": float(np.mean(bleu2)) if bleu2 else 0.0,
        "num_predictions": len(bleu1),
        "samples": samples,
        "official_metrics": coco_metrics,
        "predictions": predictions,
        "references": references,
        "degradation": degradation,
    }


def main():
    parser = argparse.ArgumentParser(description="Lightweight real-UICD caption training baseline.")
    parser.add_argument(
        "--model",
        choices=[
            "baseline",
            "degradation_aware",
            "degradation_token",
            "degradation_token_constant",
            "degradation_token_rgb",
            "degradation_token_patch",
            "yolo_object_patch",
            "mobileclip_scene_patch",
            "scene_yolo_object_patch",
        ],
        default="baseline",
    )
    parser.add_argument("--img-root-path", default="./uic_data/")
    parser.add_argument("--annotation-folder", default="./uic_data/annotations")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--limit-examples", type=int, default=640)
    parser.add_argument("--limit-val-examples", type=int, default=320)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--eval-batches", type=int, default=20)
    parser.add_argument("--gen-batches", type=int, default=0)
    parser.add_argument("--max-gen-len", type=int, default=20)
    parser.add_argument("--official-metrics", action="store_true")
    parser.add_argument("--predictions-out", default="")
    parser.add_argument("--context-json", default="")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=115201)
    parser.add_argument("--log", default="")
    parser.add_argument("--checkpoint-out", default="")
    parser.add_argument("--print-every", type=int, default=50)
    args = parser.parse_args()
    set_seed(args.seed)
    context_models = {"yolo_object_patch", "mobileclip_scene_patch", "scene_yolo_object_patch"}
    uses_context = args.model in context_models

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    context_lookup, context_dim = load_context(args.context_json)
    config = SimpleNamespace(img_root_path=args.img_root_path)
    image_field = ImageField(config=config)
    text_field = TextField(
        init_token="<bos>",
        eos_token="<eos>",
        lower=True,
        tokenize="spacy",
        remove_punctuation=True,
        nopoints=False,
    )
    dataset = UIC(image_field, text_field, "/", args.annotation_folder, args.annotation_folder)
    train_dataset, val_dataset, _ = dataset.splits
    text_field.build_vocab(train_dataset.text(), val_dataset.text(), min_freq=5)
    if args.limit_examples > 0:
        train_dataset.examples = train_dataset.examples[:args.limit_examples]
    if args.limit_val_examples > 0:
        val_dataset.examples = val_dataset.examples[:args.limit_val_examples]

    loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        drop_last=False,
    )
    dict_val_loader = DataLoader(
        val_dataset.image_dictionary({"image": image_field, "text": RawField()}),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        drop_last=False,
    )
    model = ResNet18GRUCaptioner(
        vocab_size=len(text_field.vocab),
        pad_idx=text_field.vocab.stoi["<pad>"],
        degradation_mode={
            "baseline": "none",
            "degradation_aware": "hidden",
            "degradation_token": "token",
            "degradation_token_constant": "token_constant",
            "degradation_token_rgb": "token_rgb",
            "degradation_token_patch": "token_patch",
            "yolo_object_patch": "token_patch",
            "mobileclip_scene_patch": "token_patch",
            "scene_yolo_object_patch": "token_patch",
        }[args.model],
        context_dim=context_dim if uses_context else 0,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    loss_fn = nn.NLLLoss(ignore_index=text_field.vocab.stoi["<pad>"])

    history = []
    iterator = iter(loader)
    model.train()
    for step in range(1, args.steps + 1):
        try:
            images, image_ids, captions = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            images, image_ids, captions = next(iterator)
        images = images.to(device)
        captions = captions.to(device)
        context = context_tensor(image_ids, context_lookup, context_dim, device) if uses_context else None
        logits = model(images, captions[:, :-1], context=context)
        target = captions[:, 1:].contiguous()
        loss = loss_fn(logits.reshape(-1, logits.shape[-1]), target.reshape(-1))
        optimizer.zero_grad()
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        record = {
            "step": step,
            "loss": float(loss.item()),
            "grad_norm": float(grad_norm),
        }
        if args.eval_every > 0 and (step == 1 or step % args.eval_every == 0 or step == args.steps):
            record["val"] = evaluate_loss(
                model,
                val_loader,
                loss_fn,
                device,
                args.eval_batches,
                context_lookup=context_lookup if uses_context else None,
                context_dim=context_dim if uses_context else 0,
            )
        history.append(record)
        should_print = (
            step == 1
            or step == args.steps
            or "val" in record
            or (args.print_every > 0 and step % args.print_every == 0)
        )
        if should_print:
            print(record, flush=True)

    final_val = evaluate_loss(
        model,
        val_loader,
        loss_fn,
        device,
        args.eval_batches,
        context_lookup=context_lookup if uses_context else None,
        context_dim=context_dim if uses_context else 0,
    )
    generation = None
    if args.gen_batches > 0:
        generation = evaluate_generation(
            model,
            dict_val_loader,
            text_field,
            device,
            args.gen_batches,
            args.max_gen_len,
            official_metrics=args.official_metrics,
            context_lookup=context_lookup if uses_context else None,
            context_dim=context_dim if uses_context else 0,
        )
    elif args.gen_batches < 0:
        generation = evaluate_generation(
            model,
            dict_val_loader,
            text_field,
            device,
            args.gen_batches,
            args.max_gen_len,
            official_metrics=args.official_metrics,
            context_lookup=context_lookup if uses_context else None,
            context_dim=context_dim if uses_context else 0,
        )
    summary = {
        "evidence_tier": "capped-subset real UICD training baseline",
        "model": args.model,
        "device": str(device),
        "seed": args.seed,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "limit_examples": args.limit_examples,
        "limit_val_examples": args.limit_val_examples,
        "vocab_size": len(text_field.vocab),
        "context_dim": context_dim if uses_context else 0,
        "context_json": args.context_json if uses_context else "",
        "trainable_parameters": count_parameters(model),
        "initial_loss": history[0]["loss"],
        "final_loss": history[-1]["loss"],
        "loss_delta": history[0]["loss"] - history[-1]["loss"],
        "final_val": final_val,
        "generation": generation,
        "history": history,
        "finished_at_unix": time.time(),
    }
    compact_summary = dict(summary)
    compact_summary["history"] = {
        "num_records": len(history),
        "first": history[0],
        "last": history[-1],
    }
    if compact_summary.get("generation") is not None:
        gen = compact_summary["generation"]
        compact_summary["generation"] = {
            "bleu1": gen["bleu1"],
            "bleu2": gen["bleu2"],
            "num_predictions": gen["num_predictions"],
            "samples": gen["samples"],
            "official_metrics": gen.get("official_metrics"),
        }
    print("SUMMARY", json.dumps(compact_summary, indent=2), flush=True)
    if args.log:
        path = Path(args.log)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if args.predictions_out and generation is not None:
        path = Path(args.predictions_out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({
            "model": args.model,
            "seed": args.seed,
            "steps": args.steps,
            "limit_examples": args.limit_examples,
            "limit_val_examples": args.limit_val_examples,
            "num_predictions": generation["num_predictions"],
            "official_metrics": generation.get("official_metrics"),
            "predictions": generation["predictions"],
            "references": generation["references"],
            "degradation": generation["degradation"],
        }, indent=2), encoding="utf-8")
    if args.checkpoint_out:
        path = Path(args.checkpoint_out)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "model": model.state_dict(),
            "vocab": text_field.vocab,
            "args": vars(args),
            "summary": summary,
        }, path)


if __name__ == "__main__":
    main()
