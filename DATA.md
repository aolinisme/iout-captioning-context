# Data and External Assets

This repository does not redistribute the UICD image files, annotations, model
weights, or third-party MobileCLIP source code.

## UICD Dataset

The experiments use the public UICD dataset released with:

> Li et al., "Underwater Image Captioning: Challenges, Models, and Datasets",
> ISPRS Journal of Photogrammetry and Remote Sensing, 2025.

The original UICM-SOFF authors publish dataset instructions at:

- https://gitee.com/LHY-CODE/UICD
- https://gitee.com/LHY-CODE/UICM-SOFF

In the local experiments, the downloaded dataset zip was prepared with:

```powershell
python src/prepare_uicd.py `
  --zip data_raw/UIC_underwater_image_captioning_dataset.zip `
  --out uic_data `
  --work data_raw/uicd_extracted `
  --seed 115201
```

The local split used in the paper contains 2540 training images, 317 validation
images, and 319 test images. The capped-subset paper experiments use 1280
training examples and 20 validation batches unless otherwise stated.

## MobileCLIP

MobileCLIP-S1 weights are not included. Download MobileCLIP from the original
authors or another permitted source, then pass both the checkpoint and source
directory explicitly:

```powershell
python src/precompute_mobileclip_scene_context.py `
  --root uic_data `
  --splits uic_train uic_val `
  --checkpoint third_party/mobileclip/mobileclip_s1.pt `
  --source-dir third_party/ml-mobileclip `
  --out outputs/mobileclip_scene_context.json
```

## YOLOv11

YOLO weights are not included. The scripts can download Ultralytics weights
when network access is available, or you can provide a local weight path:

```powershell
python src/precompute_yolo_context.py `
  --root uic_data `
  --splits uic_train uic_val `
  --conf 0.15 `
  --out outputs/yolo_objectness_context.json
```

