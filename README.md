# Compact Scene-Degradation Context Modeling for Underwater Captioning

This repository contains the code and compact experiment logs for:

> Compact Scene-Degradation Context Modeling for Underwater Image Captioning in
> IoUT Edge Perception

The project studies lightweight underwater image captioning for Internet of
Underwater Things (IoUT) edge perception. A compact ResNet18-GRU captioner is
augmented with regional degradation tokens, MobileCLIP-S1 scene prompt priors,
and optional YOLOv11 objectness statistics. YOLO is used only as an objectness
cue in this release, not as a trusted underwater class-label source.

## Repository Layout

```text
src/      Training, preprocessing, context extraction, and summary scripts
logs/     Compact experiment summaries and latency logs
paper/    Manuscript PDF snapshot
DATA.md   Dataset, MobileCLIP, and YOLO asset instructions
LOGS.md   Explanation of included logs
```

The repository intentionally excludes UICD images, dataset zip files, model
weights, checkpoints, and third-party source archives.

## Environment

The paper experiments were run locally with:

- Python 3.9.19
- PyTorch 2.3.1 + CUDA 11.8
- GPU: NVIDIA GeForce RTX 3070 Laptop GPU

Install a comparable environment:

```powershell
pip install -r requirements.txt
```

## Prepare Data

Download UICD from the original UICM-SOFF data source, then prepare a local
split:

```powershell
python src/prepare_uicd.py `
  --zip data_raw/UIC_underwater_image_captioning_dataset.zip `
  --out uic_data `
  --work data_raw/uicd_extracted `
  --seed 115201
```

See `DATA.md` for data-source details and asset notes.

## Smoke Test

```powershell
python src/smoke_forward.py
python src/uicd_loader_smoke.py --img-root-path uic_data --annotation-folder uic_data/annotations
```

## Example Training Commands

Baseline:

```powershell
python src/light_caption_train.py `
  --model baseline `
  --img-root-path uic_data `
  --annotation-folder uic_data/annotations `
  --steps 600 `
  --limit-examples 1280 `
  --eval-batches 20 `
  --seed 115201 `
  --log outputs/baseline_seed115201.json
```

Regional degradation token:

```powershell
python src/light_caption_train.py `
  --model degradation_token_patch `
  --img-root-path uic_data `
  --annotation-folder uic_data/annotations `
  --steps 600 `
  --limit-examples 1280 `
  --eval-batches 20 `
  --seed 115201 `
  --log outputs/degradation_token_patch_seed115201.json
```

MobileCLIP scene + degradation requires a precomputed context JSON:

```powershell
python src/precompute_mobileclip_scene_context.py `
  --root uic_data `
  --splits uic_train uic_val `
  --checkpoint third_party/mobileclip/mobileclip_s1.pt `
  --source-dir third_party/ml-mobileclip `
  --out outputs/mobileclip_scene_context.json

python src/light_caption_train.py `
  --model mobileclip_scene_patch `
  --img-root-path uic_data `
  --annotation-folder uic_data/annotations `
  --context-json outputs/mobileclip_scene_context.json `
  --steps 600 `
  --limit-examples 1280 `
  --eval-batches 20 `
  --seed 115201 `
  --log outputs/mobileclip_scene_patch_seed115201.json
```

## Summaries

Rebuild the included run tables from per-run JSON files:

```powershell
python src/summarize_paper_runs.py `
  --runs-dir outputs/paper_runs `
  --out-json outputs/paper_runs_summary.json `
  --out-md outputs/paper_runs_summary.md
```

Included summary logs are described in `LOGS.md`.

## Citation

If you use this code, please cite the manuscript and the original UICM-SOFF/UICD
work. A BibTeX entry can be added after the article receives final publication
metadata.

## Acknowledgments

This code release builds on the public UICM-SOFF codebase and UICD dataset
released by Li et al. The release also uses PyTorch, Ultralytics YOLO, and
MobileCLIP-related tooling.

