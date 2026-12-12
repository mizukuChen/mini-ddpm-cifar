# Task 7 Evaluation Summary (Latent Ablation: 16x16x4 vs 8x8x4)

## Protocol
- **Device / AMP**: `cuda` / `True`
- **FID Feature Extractor**: `torchvision Inception-v3` (`pretrained=True`, 2048-D pool3, resized to `299x299`)
- **Real Reference**: CIFAR-10 test set (`10000` images)
- **Generated Samples per Checkpoint**: `5000` (`DDIM 50 steps, eta=0.0, seed=42`)
- **f=4 Source**: `reused:/root/mini-ddpm/mini-ddpm-cifar/runs/eval_t6_ldm/eval_summary.json`

## Unified Comparison (Reconstruction, Generation & Compute)
| Variant | Latent Shape (Ratio) | VAE PSNR (dB) | VAE SSIM | VAE KL/dim | UNet Params | Downsamples (Resolutions) | Train Time (s) | Throughput (img/s) | Peak VRAM (MB) | Final FID | Sampling Latency (ms/img) |
| :--- | :---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `ldm_f2_16x16x4` | `16x16x4` (`3.0x`) | 38.86 | 0.9928 | 2.4099 | 12,849,940 | 2 (`16 -> 8 -> 4`) | 2766.64 | 1388.0 | 1270.2 | 33.3005 | 11.94 |
| `ldm_f4_8x8x4` | `8x8x4` (`12.0x`) | 28.88 | 0.9353 | 3.8754 | 12,457,540 | 1 (`8 -> 4`) | 2055.71 | 1868.0 | 685.5 | 66.7579 | 10.13 |

## End-to-End Sampling Speed Breakdown (Median)
| Variant | Batch Size | DDIM Steps | DDIM Time (s) | VAE Decode Time (s) | Total Time (s) | Latency (ms/img) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ldm_f2_16x16x4` (incl. VAE decode) | 64 | 50 | 0.7586 | 0.0057 | 0.7643 | 11.94 |
| `ldm_f4_8x8x4` (incl. VAE decode) | 64 | 50 | 0.6404 | 0.0076 | 0.6480 | 10.13 |

## Matched-Time Comparison
| Comparison Pair | Step | Cumulative Train Time (s) | FID |
| :--- | ---: | ---: | ---: |
| `ldm_f4_8x8x4` (final) | 30000 | 2055.71 | 66.7579 |
| `ldm_f2_16x16x4` (closest to f4 final time) | 20000 | 1848.84 | 34.9205 |
| `ldm_f2_16x16x4` (final) | 30000 | 2766.64 | 33.3005 |
| `ldm_f4_8x8x4` (closest to f2 final time) | 30000 | 2055.71 | 66.7579 |

## Checkpoint FID Trajectory
| Model | Step | Samples Seen | Cumulative Train Time (s) | FID |
| :--- | ---: | ---: | ---: | ---: |
| LDM f=2 (`16x16x4`) | 2000 | 256,000 | 191.66 | 84.3052 |
| LDM f=2 (`16x16x4`) | 5000 | 640,000 | 466.35 | 51.4511 |
| LDM f=2 (`16x16x4`) | 10000 | 1,280,000 | 925.68 | 41.7453 |
| LDM f=2 (`16x16x4`) | 15000 | 1,920,000 | 1391.17 | 37.4299 |
| LDM f=2 (`16x16x4`) | 20000 | 2,560,000 | 1848.84 | 34.9205 |
| LDM f=2 (`16x16x4`) | 25000 | 3,200,000 | 2306.39 | 33.8426 |
| LDM f=2 (`16x16x4`) | 30000 | 3,840,000 | 2766.64 | 33.3005 |
| LDM f=4 (`8x8x4`) | 2000 | 256,000 | 144.25 | 83.4908 |
| LDM f=4 (`8x8x4`) | 5000 | 640,000 | 351.33 | 75.2541 |
| LDM f=4 (`8x8x4`) | 10000 | 1,280,000 | 695.04 | 71.1180 |
| LDM f=4 (`8x8x4`) | 15000 | 1,920,000 | 1034.46 | 69.0978 |
| LDM f=4 (`8x8x4`) | 20000 | 2,560,000 | 1376.14 | 67.6100 |
| LDM f=4 (`8x8x4`) | 25000 | 3,200,000 | 1714.28 | 66.9543 |
| LDM f=4 (`8x8x4`) | 30000 | 3,840,000 | 2055.71 | 66.7579 |
