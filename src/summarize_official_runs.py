import argparse
import json
from pathlib import Path


def load_run(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    metrics = (data.get("generation") or {}).get("official_metrics") or {}
    bleu = metrics.get("BLEU")
    if not isinstance(bleu, list):
        bleu = [None, None, None, None]
    return {
        "model": data["model"],
        "seed": data["seed"],
        "steps": data["steps"],
        "val_loss": data["final_val"]["loss"],
        "val_ppl": data["final_val"]["perplexity"],
        "simple_bleu1": (data.get("generation") or {}).get("bleu1"),
        "simple_bleu2": (data.get("generation") or {}).get("bleu2"),
        "official_predictions": (data.get("generation") or {}).get("num_predictions"),
        "bleu1": bleu[0],
        "bleu2": bleu[1],
        "bleu3": bleu[2],
        "bleu4": bleu[3],
        "rouge": metrics.get("ROUGE") if not isinstance(metrics.get("ROUGE"), dict) else None,
        "cider": metrics.get("CIDEr") if not isinstance(metrics.get("CIDEr"), dict) else None,
        "meteor": metrics.get("METEOR") if not isinstance(metrics.get("METEOR"), dict) else None,
        "ptbtokenizer_error": metrics.get("PTBTokenizer") if isinstance(metrics.get("PTBTokenizer"), dict) else None,
        "meteor_error": metrics.get("METEOR") if isinstance(metrics.get("METEOR"), dict) else None,
        "path": str(path),
    }


def fmt(value, digits=4):
    return "" if value is None else f"{value:.{digits}f}"


def main():
    parser = argparse.ArgumentParser(description="Summarize official metric runs.")
    parser.add_argument("--runs-dir", required=True)
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--out-md", required=True)
    args = parser.parse_args()

    runs = [
        load_run(path)
        for path in sorted(Path(args.runs_dir).glob("*seed*.json"))
        if not path.name.endswith("_predictions.json")
        and not path.name.startswith("degradation_bins")
    ]
    Path(args.out_json).write_text(json.dumps({"runs": runs}, indent=2), encoding="utf-8")

    lines = [
        "# Official Metric Run Summary",
        "",
        "| Model | Seed | Val PPL | Simple B1 | Simple B2 | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | ROUGE | CIDEr | Notes |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for run in runs:
        notes = []
        if run["ptbtokenizer_error"]:
            notes.append("PTBTokenizer unavailable")
        if run["meteor_error"]:
            notes.append("METEOR unavailable")
        lines.append(
            f"| {run['model']} | {run['seed']} | {fmt(run['val_ppl'])} | "
            f"{fmt(run['simple_bleu1'])} | {fmt(run['simple_bleu2'])} | "
            f"{fmt(run['bleu1'])} | {fmt(run['bleu2'])} | {fmt(run['bleu3'])} | {fmt(run['bleu4'])} | "
            f"{fmt(run['rouge'])} | {fmt(run['cider'])} | {'; '.join(notes)} |"
        )
    Path(args.out_md).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"runs": runs}, indent=2), flush=True)


if __name__ == "__main__":
    main()
