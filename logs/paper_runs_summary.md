# Lightweight UICD Paper Run Summary

## Aggregate

| Model | Seeds | Val Loss | Val PPL | BLEU-1 | BLEU-2 | Params |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 3 | 2.5237 +/- 0.0199 | 12.4764 +/- 0.2474 | 0.4628 +/- 0.0367 | 0.1906 +/- 0.0360 | 13149422 |
| degradation_aware | 3 | 2.5168 +/- 0.0115 | 12.3892 +/- 0.1431 | 0.4596 +/- 0.0218 | 0.1931 +/- 0.0199 | 13415662 |
| degradation_token | 3 | 2.4959 +/- 0.0054 | 12.1328 +/- 0.0658 | 0.4559 +/- 0.0239 | 0.2011 +/- 0.0212 | 13876462 |
| degradation_token_constant | 3 | 2.4917 +/- 0.0131 | 12.0830 +/- 0.1584 | 0.4399 +/- 0.0311 | 0.1875 +/- 0.0280 | 13876462 |
| degradation_token_patch | 3 | 2.4873 +/- 0.0056 | 12.0286 +/- 0.0674 | 0.4638 +/- 0.0640 | 0.1971 +/- 0.0492 | 13894894 |
| degradation_token_rgb | 3 | 2.4943 +/- 0.0115 | 12.1141 +/- 0.1395 | 0.4344 +/- 0.0408 | 0.1806 +/- 0.0308 | 13876462 |
| mobileclip_scene_patch | 3 | 2.4579 +/- 0.0043 | 11.6800 +/- 0.0501 | 0.5128 +/- 0.0231 | 0.2441 +/- 0.0219 | 14628078 |
| scene_yolo_object_patch | 1 | 2.4582 +/- 0.0000 | 11.6839 +/- 0.0000 | 0.4726 +/- 0.0000 | 0.2153 +/- 0.0000 | 14634222 |
| yolo_object_patch | 3 | 2.4830 +/- 0.0032 | 11.9771 +/- 0.0389 | 0.4780 +/- 0.0179 | 0.2127 +/- 0.0105 | 14623470 |

## Paired Delta: degradation_aware - baseline

| Seed | Val Loss Delta | Val PPL Delta | Val PPL Rel % | BLEU-1 Delta | BLEU-2 Delta | Extra Params |
|---:|---:|---:|---:|---:|---:|---:|
| 115201 | -0.0155 | -0.1929 | -1.54% | -0.0051 | 0.0071 | 266240 |
| 115202 | -0.0332 | -0.4138 | -3.26% | -0.0568 | -0.0505 | 266240 |
| 115203 | 0.0279 | 0.3454 | 2.83% | 0.0523 | 0.0510 | 266240 |

Mean paired deltas:

- Val loss: -0.0069 +/- 0.0314
- Val PPL: -0.0871 +/- 0.3905
- Val PPL rel: -0.66% +/- 3.14%
- BLEU-1: -0.0032 +/- 0.0545
- BLEU-2: 0.0025 +/- 0.0509
- Extra params: 266240 +/- 0

## Paired Delta: degradation_token - baseline

| Seed | Val Loss Delta | Val PPL Delta | Val PPL Rel % | BLEU-1 Delta | BLEU-2 Delta | Extra Params |
|---:|---:|---:|---:|---:|---:|---:|
| 115201 | -0.0281 | -0.3477 | -2.77% | -0.0474 | -0.0235 | 727040 |
| 115202 | -0.0440 | -0.5460 | -4.30% | -0.0214 | -0.0077 | 727040 |
| 115203 | -0.0113 | -0.1370 | -1.12% | 0.0482 | 0.0627 | 727040 |

Mean paired deltas:

- Val loss: -0.0278 +/- 0.0164
- Val PPL: -0.3435 +/- 0.2045
- Val PPL rel: -2.73% +/- 1.59%
- BLEU-1: -0.0069 +/- 0.0495
- BLEU-2: 0.0105 +/- 0.0459
- Extra params: 727040 +/- 0

## Paired Delta: degradation_token_constant - baseline

| Seed | Val Loss Delta | Val PPL Delta | Val PPL Rel % | BLEU-1 Delta | BLEU-2 Delta | Extra Params |
|---:|---:|---:|---:|---:|---:|---:|
| 115201 | -0.0388 | -0.4769 | -3.80% | -0.0684 | -0.0366 | 727040 |
| 115202 | -0.0348 | -0.4341 | -3.42% | -0.0222 | -0.0025 | 727040 |
| 115203 | -0.0223 | -0.2691 | -2.21% | 0.0222 | 0.0298 | 727040 |

Mean paired deltas:

- Val loss: -0.0320 +/- 0.0086
- Val PPL: -0.3934 +/- 0.1097
- Val PPL rel: -3.14% +/- 0.83%
- BLEU-1: -0.0228 +/- 0.0453
- BLEU-2: -0.0031 +/- 0.0332
- Extra params: 727040 +/- 0

## Paired Delta: degradation_token_patch - baseline

| Seed | Val Loss Delta | Val PPL Delta | Val PPL Rel % | BLEU-1 Delta | BLEU-2 Delta | Extra Params |
|---:|---:|---:|---:|---:|---:|---:|
| 115201 | -0.0469 | -0.5742 | -4.58% | -0.0170 | -0.0024 | 745472 |
| 115202 | -0.0542 | -0.6692 | -5.28% | -0.0888 | -0.0732 | 745472 |
| 115203 | -0.0082 | -0.0998 | -0.82% | 0.1089 | 0.0952 | 745472 |

Mean paired deltas:

- Val loss: -0.0364 +/- 0.0247
- Val PPL: -0.4477 +/- 0.3050
- Val PPL rel: -3.56% +/- 2.40%
- BLEU-1: 0.0010 +/- 0.1001
- BLEU-2: 0.0065 +/- 0.0846
- Extra params: 745472 +/- 0

## Paired Delta: degradation_token_rgb - baseline

| Seed | Val Loss Delta | Val PPL Delta | Val PPL Rel % | BLEU-1 Delta | BLEU-2 Delta | Extra Params |
|---:|---:|---:|---:|---:|---:|---:|
| 115201 | -0.0238 | -0.2954 | -2.35% | -0.0865 | -0.0487 | 727040 |
| 115202 | -0.0451 | -0.5596 | -4.41% | -0.0228 | -0.0080 | 727040 |
| 115203 | -0.0192 | -0.2318 | -1.90% | 0.0242 | 0.0268 | 727040 |

Mean paired deltas:

- Val loss: -0.0294 +/- 0.0138
- Val PPL: -0.3623 +/- 0.1739
- Val PPL rel: -2.89% +/- 1.34%
- BLEU-1: -0.0284 +/- 0.0556
- BLEU-2: -0.0100 +/- 0.0378
- Extra params: 727040 +/- 0

## Paired Delta: mobileclip_scene_patch - baseline

| Seed | Val Loss Delta | Val PPL Delta | Val PPL Rel % | BLEU-1 Delta | BLEU-2 Delta | Extra Params |
|---:|---:|---:|---:|---:|---:|---:|
| 115201 | -0.0673 | -0.8159 | -6.50% | 0.0302 | 0.0460 | 1478656 |
| 115202 | -0.0868 | -1.0544 | -8.31% | 0.0027 | 0.0005 | 1478656 |
| 115203 | -0.0434 | -0.5187 | -4.25% | 0.1173 | 0.1142 | 1478656 |

Mean paired deltas:

- Val loss: -0.0658 +/- 0.0217
- Val PPL: -0.7964 +/- 0.2684
- Val PPL rel: -6.36% +/- 2.04%
- BLEU-1: 0.0501 +/- 0.0598
- BLEU-2: 0.0536 +/- 0.0573
- Extra params: 1478656 +/- 0

## Paired Delta: scene_yolo_object_patch - baseline

| Seed | Val Loss Delta | Val PPL Delta | Val PPL Rel % | BLEU-1 Delta | BLEU-2 Delta | Extra Params |
|---:|---:|---:|---:|---:|---:|---:|
| 115201 | -0.0710 | -0.8603 | -6.86% | -0.0031 | 0.0152 | 1484800 |

Mean paired deltas:

- Val loss: -0.0710 +/- 0.0000
- Val PPL: -0.8603 +/- 0.0000
- Val PPL rel: -6.86% +/- 0.00%
- BLEU-1: -0.0031 +/- 0.0000
- BLEU-2: 0.0152 +/- 0.0000
- Extra params: 1484800 +/- 0

## Paired Delta: yolo_object_patch - baseline

| Seed | Val Loss Delta | Val PPL Delta | Val PPL Rel % | BLEU-1 Delta | BLEU-2 Delta | Extra Params |
|---:|---:|---:|---:|---:|---:|---:|
| 115201 | -0.0495 | -0.6061 | -4.83% | 0.0061 | 0.0160 | 1474048 |
| 115202 | -0.0572 | -0.7056 | -5.56% | -0.0328 | -0.0199 | 1474048 |
| 115203 | -0.0154 | -0.1862 | -1.53% | 0.0724 | 0.0703 | 1474048 |

Mean paired deltas:

- Val loss: -0.0407 +/- 0.0223
- Val PPL: -0.4993 +/- 0.2756
- Val PPL rel: -3.97% +/- 2.15%
- BLEU-1: 0.0152 +/- 0.0532
- BLEU-2: 0.0221 +/- 0.0454
- Extra params: 1474048 +/- 0

## Paired Delta: degradation token - degradation aware

| Seed | Val Loss Delta | Val PPL Delta | Val PPL Rel % | BLEU-1 Delta | BLEU-2 Delta | Extra Params |
|---:|---:|---:|---:|---:|---:|---:|
| 115201 | -0.0126 | -0.1548 | -1.25% | -0.0424 | -0.0307 | 460800 |
| 115202 | -0.0108 | -0.1322 | -1.08% | 0.0354 | 0.0428 | 460800 |
| 115203 | -0.0392 | -0.4823 | -3.84% | -0.0040 | 0.0117 | 460800 |

Mean paired deltas:

- Val loss: -0.0209 +/- 0.0159
- Val PPL: -0.2564 +/- 0.1960
- Val PPL rel: -2.06% +/- 1.55%
- BLEU-1: -0.0037 +/- 0.0389
- BLEU-2: 0.0080 +/- 0.0369
- Extra params: 460800 +/- 0

## Paired Delta: degradation token - degradation token constant

| Seed | Val Loss Delta | Val PPL Delta | Val PPL Rel % | BLEU-1 Delta | BLEU-2 Delta | Extra Params |
|---:|---:|---:|---:|---:|---:|---:|
| 115201 | 0.0106 | 0.1292 | 1.07% | 0.0210 | 0.0130 | 0 |
| 115202 | -0.0092 | -0.1119 | -0.91% | 0.0008 | -0.0052 | 0 |
| 115203 | 0.0110 | 0.1321 | 1.11% | 0.0260 | 0.0329 | 0 |

Mean paired deltas:

- Val loss: 0.0042 +/- 0.0116
- Val PPL: 0.0498 +/- 0.1400
- Val PPL rel: 0.42% +/- 1.16%
- BLEU-1: 0.0159 +/- 0.0134
- BLEU-2: 0.0136 +/- 0.0191
- Extra params: 0 +/- 0

## Paired Delta: degradation token patch - degradation token constant

| Seed | Val Loss Delta | Val PPL Delta | Val PPL Rel % | BLEU-1 Delta | BLEU-2 Delta | Extra Params |
|---:|---:|---:|---:|---:|---:|---:|
| 115201 | -0.0081 | -0.0973 | -0.81% | 0.0514 | 0.0341 | 18432 |
| 115202 | -0.0194 | -0.2351 | -1.92% | -0.0666 | -0.0707 | 18432 |
| 115203 | 0.0141 | 0.1693 | 1.42% | 0.0867 | 0.0654 | 18432 |

Mean paired deltas:

- Val loss: -0.0045 +/- 0.0170
- Val PPL: -0.0544 +/- 0.2056
- Val PPL rel: -0.44% +/- 1.70%
- BLEU-1: 0.0238 +/- 0.0803
- BLEU-2: 0.0096 +/- 0.0713
- Extra params: 18432 +/- 0

## Paired Delta: degradation token rgb - degradation token constant

| Seed | Val Loss Delta | Val PPL Delta | Val PPL Rel % | BLEU-1 Delta | BLEU-2 Delta | Extra Params |
|---:|---:|---:|---:|---:|---:|---:|
| 115201 | 0.0149 | 0.1815 | 1.50% | -0.0181 | -0.0121 | 0 |
| 115202 | -0.0103 | -0.1255 | -1.02% | -0.0006 | -0.0055 | 0 |
| 115203 | 0.0031 | 0.0373 | 0.31% | 0.0020 | -0.0030 | 0 |

Mean paired deltas:

- Val loss: 0.0026 +/- 0.0126
- Val PPL: 0.0311 +/- 0.1536
- Val PPL rel: 0.26% +/- 1.27%
- BLEU-1: -0.0056 +/- 0.0109
- BLEU-2: -0.0069 +/- 0.0047
- Extra params: 0 +/- 0
