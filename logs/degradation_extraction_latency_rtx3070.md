# Regional Degradation Extraction Latency

- Device: `cpu+cuda`
- CUDA device: `NVIDIA GeForce RTX 3070 Laptop GPU`
- Split: `uic_val`
- Images: `128`
- Root: `uic_data/uic_val`
- Feature: `30-D global + 2x2 regional RGB/brightness/contrast/color-cast statistics`

| Extractor | Images | Mean ms/img | P50 ms/img | P90 ms/img | FPS | Notes |
|---|---:|---:|---:|---:|---:|---|
| Regional degradation token (CPU) | 128 | 4.848 | 4.820 | 5.011 | 206.22 | batch=32 |
| Regional degradation token (CUDA) | 128 | 1.746 | 1.760 | 1.866 | 572.52 | batch=32 |
