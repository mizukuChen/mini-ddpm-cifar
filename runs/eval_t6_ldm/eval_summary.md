# Task 6 Evaluation Summary (Pixel DDPM vs Latent LDM)

## Protocol
- **Device / AMP**: `cuda` / `True`
- **FID Feature Extractor**: `torchvision Inception-v3` (`pretrained=True`, 2048-D pool3, resized to `299x299`)
- **Real Reference**: CIFAR-10 test set (`10000` images)
- **Generated Samples per Checkpoint**: `5000` (`DDIM 50 steps, eta=0.0, seed=42`)

## Training Cost & Model Comparison
| Model | Params | Steps | Samples Seen | Train Time (s) | Throughput (img/s) | Peak VRAM (MB) | Final FID |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pixel DDPM (`32x32`) | 13,209,603 | 30000 | 3,840,000 | 2287.25 | 1678.9 | 2715.9 | 30.7853 |
| Latent LDM (`8x8x4`) | 12,457,540 | 30000 | 3,840,000 | 2055.71 | 1868.0 | 685.5 | 66.7579 |

## End-to-End Sampling Speed (Median)
| Model | Batch Size | DDIM Steps | DDIM Time (s) | VAE Decode Time (s) | Total Time (s) | Latency (ms/img) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pixel DDPM | 64 | 50 | 0.9404 | 0.0000 | 0.9404 | 14.69 |
| Latent LDM (incl. VAE decode) | 64 | 50 | 0.6404 | 0.0076 | 0.6480 | 10.13 |

## Checkpoint FID Trajectory
| Model | Step | Samples Seen | Cumulative Train Time (s) | FID |
| :--- | ---: | ---: | ---: | ---: |
| Pixel DDPM | 2000 | 256,000 | 161.61 | 98.9531 |
| Pixel DDPM | 5000 | 640,000 | 387.92 | 55.7796 |
| Pixel DDPM | 10000 | 1,280,000 | 767.73 | 41.2427 |
| Pixel DDPM | 15000 | 1,920,000 | 1142.50 | 35.7233 |
| Pixel DDPM | 20000 | 2,560,000 | 1528.58 | 33.1475 |
| Pixel DDPM | 25000 | 3,200,000 | 1906.90 | 31.4047 |
| Pixel DDPM | 30000 | 3,840,000 | 2287.25 | 30.7853 |
| Latent LDM | 2000 | 256,000 | 144.25 | 83.4908 |
| Latent LDM | 5000 | 640,000 | 351.33 | 75.2541 |
| Latent LDM | 10000 | 1,280,000 | 695.04 | 71.1180 |
| Latent LDM | 15000 | 1,920,000 | 1034.46 | 69.0978 |
| Latent LDM | 20000 | 2,560,000 | 1376.14 | 67.6100 |
| Latent LDM | 25000 | 3,200,000 | 1714.28 | 66.9543 |
| Latent LDM | 30000 | 3,840,000 | 2055.71 | 66.7579 |
