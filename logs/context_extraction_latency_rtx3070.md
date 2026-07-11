# Context Extraction Latency

- Device: `cuda`
- CUDA device: `NVIDIA GeForce RTX 3070 Laptop GPU`
- Split: `uic_val`
- Images: `128`
- Root: `uic_data/uic_val`

| Context extractor | Images | Mean ms/img | P50 ms/img | P90 ms/img | FPS | Notes |
|---|---:|---:|---:|---:|---:|---|
| MobileCLIP-S1 scene context | 128 | 6.67 | 6.46 | 8.10 | 149.91 | batch=32, prompts=12 |
| YOLOv11n objectness context | 128 | 23.52 | 22.33 | 28.66 | 42.50 | imgsz=640, conf=0.15, with boxes=84, avg boxes=1.30 |
