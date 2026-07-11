# Local Experiments

## Environment

Current tested environment:

- Python 3.12.5
- PyTorch 2.11.0+cpu
- Torchvision 0.26.0+cpu

GPU environment:

- Conda env: `py39_pytorch2.3.1`
- Python 3.9.19
- PyTorch 2.3.1+cu118
- CUDA available: true
- GPU: NVIDIA GeForce RTX 3070 Laptop GPU

## Completed Smoke Tests

Forward pass:

```powershell
python smoke_forward.py
```

Expected evidence:

```text
{'device': 'cpu', 'output_shape': (2, 4, 12), 'finite': True}
```

Synthetic training:

```powershell
python synthetic_train.py --steps 20 --batch-size 4 --log outputs/uicm_soff_synthetic_train_20step.json
```

Observed on 2026-06-28:

```text
initial_loss: 3.008920907974243
final_loss: 0.2811003625392914
loss_delta: 2.727820545434952
```

This is only a synthetic smoke test. Do not report it as a UICD result.

GPU forward pass:

```powershell
python smoke_forward.py
```

Observed on 2026-06-28:

```text
{'device': 'cuda', 'output_shape': (2, 4, 12), 'finite': True}
```

GPU synthetic training:

```powershell
python synthetic_train.py --steps 20 --batch-size 4 --log outputs/uicm_soff_synthetic_train_20step_gpu.json
```

Observed on 2026-06-28:

```text
device: cuda
seed: 115201
initial_loss: 2.947006940841675
final_loss: 0.373226523399353
loss_delta: 2.5737804174423218
```

This is only a synthetic GPU smoke test. Do not report it as a UICD result.

## Official UICD Data

The official dataset zip was confirmed on Baidu Netdisk:

- File name: `UIC(underwater image captioning dataset).zip`
- Size: `425.6M`
- Extraction code: `8o30`

After downloading it manually:

```powershell
python prepare_uicd.py --zip data_raw/UIC_underwater_image_captioning_dataset.zip --out uic_data
```

Full official training/testing still also needs:

- SAF/object box JSON passed via `--file_saf_path`
- Degradation CNN checkpoint passed via `--degradation_path`
- A full official run command after those files are present
