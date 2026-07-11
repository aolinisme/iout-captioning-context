import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np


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


def load_predictions(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    predictions = data["predictions"]
    references = data["references"]
    degradation = data["degradation"]
    scores = []
    for pred, refs in zip(predictions, references):
        pred_tokens = pred.split()
        ref_tokens = [ref.split() for ref in refs]
        scores.append({
            "bleu1": bleu_n(ref_tokens, pred_tokens, 1),
            "bleu2": bleu_n(ref_tokens, pred_tokens, 2),
        })
    return {
        "model": data["model"],
        "seed": data["seed"],
        "num_predictions": data["num_predictions"],
        "official_metrics": data.get("official_metrics"),
        "predictions": predictions,
        "references": references,
        "degradation": degradation,
        "scores": scores,
        "path": str(path),
    }


def bin_indices(values):
    values = np.asarray(values, dtype=float)
    q1, q2 = np.quantile(values, [1 / 3, 2 / 3])
    return {
        "low": np.where(values <= q1)[0].tolist(),
        "mid": np.where((values > q1) & (values <= q2))[0].tolist(),
        "high": np.where(values > q2)[0].tolist(),
    }, [float(q1), float(q2)]


def mean_metric(run, indices, metric):
    vals = [run["scores"][i][metric] for i in indices]
    return float(np.mean(vals)) if vals else 0.0


def format_metric(value):
    if isinstance(value, list):
        return ", ".join(f"{x:.4f}" for x in value)
    if isinstance(value, dict):
        return f"{value.get('error', 'error')}: {value.get('message', '')}"
    if value is None:
        return ""
    return f"{value:.4f}"


def main():
    parser = argparse.ArgumentParser(description="Compare caption metrics across degradation bins.")
    parser.add_argument("--prediction", action="append", required=True, help="Prediction JSON from light_caption_train.py")
    parser.add_argument("--reference-model", default="baseline")
    parser.add_argument("--bin-metric", default="degradation_mix")
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--out-md", required=True)
    args = parser.parse_args()

    runs = [load_predictions(path) for path in args.prediction]
    ref_runs = [run for run in runs if run["model"] == args.reference_model]
    if not ref_runs:
        raise SystemExit(f"Missing reference model: {args.reference_model}")
    ref_run = ref_runs[0]
    ref_values = [item[args.bin_metric] for item in ref_run["degradation"]]
    bins, thresholds = bin_indices(ref_values)

    rows = []
    for run in runs:
        if run["num_predictions"] != ref_run["num_predictions"]:
            raise SystemExit(f"Prediction count mismatch: {run['path']}")
        for bin_name, indices in bins.items():
            rows.append({
                "model": run["model"],
                "seed": run["seed"],
                "bin_metric": args.bin_metric,
                "bin": bin_name,
                "count": len(indices),
                "bleu1": mean_metric(run, indices, "bleu1"),
                "bleu2": mean_metric(run, indices, "bleu2"),
            })

    summary = {
        "reference_model": args.reference_model,
        "bin_metric": args.bin_metric,
        "thresholds": thresholds,
        "runs": [
            {
                "model": run["model"],
                "seed": run["seed"],
                "num_predictions": run["num_predictions"],
                "official_metrics": run["official_metrics"],
                "path": run["path"],
            }
            for run in runs
        ],
        "rows": rows,
    }
    Path(args.out_json).write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines = [
        "# Degradation-Bin Generation Analysis",
        "",
        f"Reference model for bins: `{args.reference_model}`",
        f"Bin metric: `{args.bin_metric}`",
        f"Thresholds: `{thresholds[0]:.6f}`, `{thresholds[1]:.6f}`",
        "",
        "## Official Metrics",
        "",
        "| Model | Seed | Predictions | BLEU | METEOR | ROUGE | CIDEr |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for run in runs:
        metrics = run["official_metrics"] or {}
        lines.append(
            f"| {run['model']} | {run['seed']} | {run['num_predictions']} | "
            f"{format_metric(metrics.get('BLEU'))} | {format_metric(metrics.get('METEOR'))} | "
            f"{format_metric(metrics.get('ROUGE'))} | {format_metric(metrics.get('CIDEr'))} |"
        )

    lines += [
        "",
        "## Simple BLEU By Degradation Bin",
        "",
        "| Model | Seed | Bin | Count | BLEU-1 | BLEU-2 |",
        "|---|---:|---|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['model']} | {row['seed']} | {row['bin']} | {row['count']} | "
            f"{row['bleu1']:.4f} | {row['bleu2']:.4f} |"
        )

    Path(args.out_md).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"thresholds": thresholds, "rows": rows}, indent=2), flush=True)


if __name__ == "__main__":
    main()
