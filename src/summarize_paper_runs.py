import argparse
import json
from pathlib import Path

import numpy as np


METRICS = ["val_loss", "val_ppl", "bleu1", "bleu2", "params"]
DELTA_METRICS = [
    "val_loss_delta",
    "val_ppl_delta",
    "val_ppl_rel_percent",
    "bleu1_delta",
    "bleu2_delta",
    "params_extra",
]


def load_run(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    generation = data.get("generation") or {}
    return {
        "model": data["model"],
        "seed": data["seed"],
        "val_loss": data["final_val"]["loss"],
        "val_ppl": data["final_val"]["perplexity"],
        "bleu1": generation.get("bleu1"),
        "bleu2": generation.get("bleu2"),
        "params": data["trainable_parameters"],
        "path": str(path),
    }


def mean_std(values):
    arr = np.array(values, dtype=float)
    return float(arr.mean()), float(arr.std(ddof=1)) if len(arr) > 1 else 0.0


def paired_delta(candidate_runs, reference_runs):
    paired = []
    refs = {run["seed"]: run for run in reference_runs}
    cands = {run["seed"]: run for run in candidate_runs}
    for seed in sorted(set(refs) & set(cands)):
        ref = refs[seed]
        cand = cands[seed]
        paired.append({
            "seed": seed,
            "val_loss_delta": cand["val_loss"] - ref["val_loss"],
            "val_ppl_delta": cand["val_ppl"] - ref["val_ppl"],
            "val_ppl_rel_percent": (cand["val_ppl"] - ref["val_ppl"]) / ref["val_ppl"] * 100,
            "bleu1_delta": cand["bleu1"] - ref["bleu1"],
            "bleu2_delta": cand["bleu2"] - ref["bleu2"],
            "params_extra": cand["params"] - ref["params"],
        })
    return paired


def summarize_paired(paired):
    return {
        metric: mean_std([item[metric] for item in paired])
        for metric in DELTA_METRICS
    } if paired else {}


def append_paired_section(lines, title, paired, paired_summary):
    lines += [
        "",
        f"## Paired Delta: {title}",
        "",
        "| Seed | Val Loss Delta | Val PPL Delta | Val PPL Rel % | BLEU-1 Delta | BLEU-2 Delta | Extra Params |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for item in paired:
        lines.append(
            f"| {item['seed']} | {item['val_loss_delta']:.4f} | {item['val_ppl_delta']:.4f} | "
            f"{item['val_ppl_rel_percent']:.2f}% | {item['bleu1_delta']:.4f} | "
            f"{item['bleu2_delta']:.4f} | {item['params_extra']} |"
        )
    if paired_summary:
        lines += [
            "",
            "Mean paired deltas:",
            "",
            f"- Val loss: {paired_summary['val_loss_delta'][0]:.4f} +/- {paired_summary['val_loss_delta'][1]:.4f}",
            f"- Val PPL: {paired_summary['val_ppl_delta'][0]:.4f} +/- {paired_summary['val_ppl_delta'][1]:.4f}",
            f"- Val PPL rel: {paired_summary['val_ppl_rel_percent'][0]:.2f}% +/- {paired_summary['val_ppl_rel_percent'][1]:.2f}%",
            f"- BLEU-1: {paired_summary['bleu1_delta'][0]:.4f} +/- {paired_summary['bleu1_delta'][1]:.4f}",
            f"- BLEU-2: {paired_summary['bleu2_delta'][0]:.4f} +/- {paired_summary['bleu2_delta'][1]:.4f}",
            f"- Extra params: {paired_summary['params_extra'][0]:.0f} +/- {paired_summary['params_extra'][1]:.0f}",
        ]


def main():
    parser = argparse.ArgumentParser(description="Summarize lightweight UICD paper runs.")
    parser.add_argument("--runs-dir", default="outputs/paper_runs")
    parser.add_argument("--out-json", default="outputs/paper_runs_summary.json")
    parser.add_argument("--out-md", default="outputs/paper_runs_summary.md")
    args = parser.parse_args()

    runs = [load_run(path) for path in sorted(Path(args.runs_dir).glob("*.json"))]
    grouped = {}
    for run in runs:
        grouped.setdefault(run["model"], []).append(run)

    aggregate = {}
    for model, items in grouped.items():
        aggregate[model] = {
            metric: mean_std([item[metric] for item in items if item[metric] is not None])
            for metric in METRICS
        }

    baseline_runs = grouped.get("baseline", [])
    paired_by_model = {}
    paired_summary_by_model = {}
    for model, items in sorted(grouped.items()):
        if model == "baseline":
            continue
        paired_by_model[model] = paired_delta(items, baseline_runs)
        paired_summary_by_model[model] = summarize_paired(paired_by_model[model])

    variant_pairs = {}
    variant_pair_summaries = {}
    if "degradation_aware" in grouped and "degradation_token" in grouped:
        key = "degradation_token_minus_degradation_aware"
        variant_pairs[key] = paired_delta(grouped["degradation_token"], grouped["degradation_aware"])
        variant_pair_summaries[key] = summarize_paired(variant_pairs[key])
    if "degradation_token_constant" in grouped:
        for model in ["degradation_token", "degradation_token_rgb", "degradation_token_patch"]:
            if model in grouped:
                key = f"{model}_minus_degradation_token_constant"
                variant_pairs[key] = paired_delta(grouped[model], grouped["degradation_token_constant"])
                variant_pair_summaries[key] = summarize_paired(variant_pairs[key])

    paired = paired_by_model.get("degradation_token", [])
    paired_summary = paired_summary_by_model.get("degradation_token", {})

    summary = {
        "runs": runs,
        "aggregate": aggregate,
        "paired": paired,
        "paired_summary": paired_summary,
        "paired_by_model": paired_by_model,
        "paired_summary_by_model": paired_summary_by_model,
        "variant_pairs": variant_pairs,
        "variant_pair_summaries": variant_pair_summaries,
    }
    Path(args.out_json).write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines = [
        "# Lightweight UICD Paper Run Summary",
        "",
        "## Aggregate",
        "",
        "| Model | Seeds | Val Loss | Val PPL | BLEU-1 | BLEU-2 | Params |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for model, items in sorted(grouped.items()):
        agg = aggregate[model]
        lines.append(
            f"| {model} | {len(items)} | "
            f"{agg['val_loss'][0]:.4f} +/- {agg['val_loss'][1]:.4f} | "
            f"{agg['val_ppl'][0]:.4f} +/- {agg['val_ppl'][1]:.4f} | "
            f"{agg['bleu1'][0]:.4f} +/- {agg['bleu1'][1]:.4f} | "
            f"{agg['bleu2'][0]:.4f} +/- {agg['bleu2'][1]:.4f} | "
            f"{agg['params'][0]:.0f} |"
        )
    for model in sorted(paired_by_model):
        append_paired_section(
            lines,
            f"{model} - baseline",
            paired_by_model[model],
            paired_summary_by_model[model],
        )
    for key in sorted(variant_pairs):
        append_paired_section(
            lines,
            key.replace("_minus_", " - ").replace("_", " "),
            variant_pairs[key],
            variant_pair_summaries[key],
        )
    Path(args.out_md).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary["paired_summary_by_model"], indent=2))


if __name__ == "__main__":
    main()
