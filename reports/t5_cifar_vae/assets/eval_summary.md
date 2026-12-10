# Task 5: CIFAR-10 VAE Evaluation Summary

| Model | Latent | Ratio | Params | PSNR (dB) | SSIM | MSE/px | KL/dim | mu_std | z_std |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| vae_f2_16x16x4 | 4x16x16 | 3.0x | 2,843,979 | 38.86 ± 3.05 | 0.9928 ± 0.0057 | 0.00067 | 2.4099 | 0.9679 | 0.9782 |
| vae_f4_8x8x4 | 4x8x8 | 12.0x | 11,781,067 | 28.88 ± 3.06 | 0.9353 ± 0.0345 | 0.00648 | 3.8754 | 1.0146 | 1.0149 |

Evaluated on 10000 CIFAR-10 test images (deterministic reconstruction via posterior mean `mu`).