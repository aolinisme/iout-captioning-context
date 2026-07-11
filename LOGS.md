# Experiment Logs

The `logs/` directory contains compact evidence files used to draft the paper.
Large per-image feature files, datasets, checkpoints, and raw images are not
included.

## Main Result Summaries

- `logs/paper_runs_summary.md`: three-seed capped-subset summary for baseline,
  degradation, MobileCLIP scene, YOLO objectness, and combined variants.
- `logs/paper_runs_summary.json`: machine-readable version of the same summary.
- `logs/official_runs_summary.md`: seed-115201 official-style BLEU, ROUGE, and
  CIDEr summary.
- `logs/official_runs_summary.json`: machine-readable official-style summary.

## Latency Summaries

- `logs/context_extraction_latency_rtx3070.md`: MobileCLIP-S1 and YOLOv11n
  context extraction latency on RTX 3070.
- `logs/degradation_extraction_latency_rtx3070.md`: regional degradation token
  extraction latency on RTX 3070.
- `logs/paper_runs_latency_context_variants_rtx3070.json`: decoder/context
  latency evidence used for the paper figures.

## Evidence Boundary

These logs are local capped-subset evidence, not full official UICD benchmark
results. PTBTokenizer and METEOR were unavailable in the local Windows
environment, so the generation metrics should be interpreted as same-setting
comparisons among the tested variants.

