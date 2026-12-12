# mini-ddpm-cifar

基于 PyTorch 在 **CIFAR-10（$32\times 32\times 3$ RGB）** 上从零实现图像 VAE、潜空间扩散（LDM）、潜空间压缩率消融以及类别条件 Classifier-Free Guidance（CFG）生成模型（对应题目 5–8）。

| 题目 | 任务内容 | 状态 | 实验报告 |
| :---: | :--- | :---: | :--- |
| **题目 5** | `mini-ddpm-cifar-vae`：训练 $16\times16\times4$ 与 $8\times8\times4$ 纯卷积 VAE | ✅ 已完成 | [REPORT.md](reports/t5_cifar_vae/REPORT.md) |
| **题目 6** | `mini-ddpm-cifar-ldm`：比较像素空间扩散与潜空间扩散 | ✅ 已完成 | [REPORT.md](reports/t6_cifar_ldm/REPORT.md) |
| **题目 7** | `mini-ddpm-latent-ablation`：比较不同 VAE latent 压缩率对扩散生成的影响 | ✅ 已完成 | [REPORT.md](reports/t7_latent_ablation/REPORT.md) |
| **题目 8** | `mini-ddpm-cifar-conditional`：CIFAR-10 10 类条件嵌入与 CFG 生成 | ✅ 已完成 | [REPORT.md](reports/t8_cifar_conditional/REPORT.md) |

---

## 1. 项目目录结构

```text
mini-ddpm-cifar/
├── configs/                # 模型与训练配置（vae_f2_16x16x4.json, ddpm_pixel_32x32.json, ldm_f4_8x8x4.json 等）
├── src/
│   ├── data/               # cifar10.py & latents.py：CIFAR-10 加载、离线潜空间缓存与缩放系数估计
│   ├── models/             # vae.py & unet.py：纯卷积 ConvVAE 与像素/潜空间可配置 UNet
│   ├── diffusion/          # gaussian_diffusion.py & ema.py：线性/余弦调度、DDIM 采样与 EMA
│   └── eval/               # image_metrics.py & fid.py：PSNR / SSIM 与 Inception-v3 FID 评估
├── scripts/                # 训练与评估入口（train_vae.py, encode_latents.py, train_diffusion.py, eval_ldm.py 等）
├── runs/                   # 模型权重（best.pt）、训练日志（history.csv）、损失曲线与中间图
├── reports/
│   ├── t5_cifar_vae/       # 题目 5 实验报告与可视化资产
│   ├── t6_cifar_ldm/       # 题目 6 报告目录
│   ├── t7_latent_ablation/ # 题目 7 报告目录
│   └── t8_cifar_conditional/ # 题目 8 报告目录
└── README.md               # 项目说明与复现指南
```

---

## 2. 环境配置与数据准备

推荐使用 Conda 环境：

```bash
conda create -n mini-ddpm python=3.11 -y
conda activate mini-ddpm

# 方式 A：本地 CPU 环境
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install matplotlib numpy pillow

# 方式 B：云端已预装 CUDA 版 PyTorch (2.x) 镜像
pip install matplotlib numpy pillow
```

> 以下命令均在项目根目录 `mini-ddpm-cifar/` 下通过 `python -m` 运行。脚本默认复用同级 `../_shared/datasets` 下的 CIFAR-10 数据集（若不存在则自动下载，也可通过 `--data-dir` 指定自定义路径）。

---

## 3. 题目 5：`mini-ddpm-cifar-vae`（CIFAR-10 图像 VAE）

设计同一套纯卷积 ResNet 编解码器（`GroupNorm + SiLU + Conv3×3`，无 `Tanh` 线性输出），在统一训练预算（`50 epochs`、`batch_size=128`、`AdamW lr=2e-4 → 1e-5`、`kl_weight=1e-3`、5 轮 KL Warmup）下对比 **$16\times16\times4$（$f=2$）** 与 **$8\times8\times4$（$f=4$）** 两种压缩尺度。完整分析见 [reports/t5_cifar_vae/REPORT.md](reports/t5_cifar_vae/REPORT.md)。

### 3.1 复现命令

```bash
# 1. 本地 CPU 快速冒烟验证
python -m scripts.train_vae --config configs/vae_f2_16x16x4.json --smoke
python -m scripts.train_vae --config configs/vae_f4_8x8x4.json --smoke
python -m scripts.eval_vae --smoke

# 2. 云端 GPU 正式训练（RTX 4090 D 启用 AMP 约 15–19 分钟/模型）
python -m scripts.train_vae --config configs/vae_f2_16x16x4.json --amp --num-workers 4
python -m scripts.train_vae --config configs/vae_f4_8x8x4.json --amp --num-workers 4

# 3. 10,000 张 CIFAR-10 测试集统一评估与图表生成
python -m scripts.eval_vae --num-workers 4
```

### 3.2 核心实验结果速览（RTX 4090 D，10,000 张测试集）

| 模型 | Latent (压缩比) | 总参数量 | 训练耗时 (Best) | PSNR (dB) | SSIM | `MSE/px` | `KL/dim` | `z_std` |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `vae_f2_16x16x4` | `4×16×16` (`3.0×`) | `2,843,979` | `911.87 s` (Ep 49) | **38.86 ± 3.05** | **0.9928 ± 0.0057** | `0.00067` | `2.4099` | `0.9782` |
| `vae_f4_8x8x4` *(选定用于题目 6)* | `4×8×8` (`12.0×`) | `11,781,067` | `1123.88 s` (Ep 45) | **28.88 ± 3.06** | **0.9353 ± 0.0345** | `0.00648` | `3.8754` | `1.0149` |

**确定性重建与标准正态先验采样对比：**

![CIFAR-10 十类确定性重建对比](reports/t5_cifar_vae/assets/recon_comparison_grid.png)

![标准正态先验采样 8×8 网格对比](reports/t5_cifar_vae/assets/prior_comparison.png)

---

## 4. 题目 6：`mini-ddpm-cifar-ldm`（像素空间扩散 vs 潜空间扩散）

冻结题目 5 选定的 `vae_f4_8x8x4`（$8\times 8\times 4$），以离线重参数化后验采样 $z$ 配合训练集全局缩放系数（`scale_factor=0.983375`）构建潜空间扩散流程（**Latent LDM**），并在参数量接近（`12.46M` vs `13.21M`）、统一 `batch_size=128`、`30,000 steps` 与 `50` 步 DDIM（$\eta=0$）下与 **Pixel DDPM（$32\times 32\times 3$）** 对比训练耗时、峰值显存、端到端采样耗时与 FID 轨迹。完整分析见 [reports/t6_cifar_ldm/REPORT.md](reports/t6_cifar_ldm/REPORT.md)。

### 4.1 复现命令

```bash
# 1. 本地 CPU 快速冒烟验证
python -m scripts.encode_latents --smoke
python -m scripts.train_diffusion --config configs/ddpm_pixel_32x32.json --smoke
python -m scripts.train_diffusion --config configs/ldm_f4_8x8x4.json --smoke
python -m scripts.eval_ldm --smoke

# 2. 云端 GPU 全量离线编码、双流程正式训练与统一 FID 评估（RTX 3090, AMP bf16）
python -m scripts.encode_latents --amp --num-workers 4
python -m scripts.train_diffusion --config configs/ldm_f4_8x8x4.json --amp
python -m scripts.train_diffusion --config configs/ddpm_pixel_32x32.json --amp
python -m scripts.eval_ldm --amp --num-workers 4
```

### 4.2 核心实验结果速览（RTX 3090，30,000 步 / 50 步 DDIM）

> 注：冻结 VAE 预训练耗时 `1123.88 s`（RTX 4090 D）与 50,000 张训练集离线编码耗时 `6.86 s`（RTX 3090）均单独统计，不计入 LDM 训练时间。

| 模型 | 参数量 | 训练耗时 | 训练峰值显存 | 端到端采样耗时 (`bsz=64`, 50 步) | 最终 FID (`5,000` 样本) |
| :--- | ---: | ---: | ---: | :--- | ---: |
| **Pixel DDPM** (`3×32×32`) | `13,209,603` | `2287.25 s` | `2715.9 MB` | `0.9404 s` (`14.69 ms/img`) | **30.7853** |
| **Latent LDM** (`4×8×8`) | `12,457,540` | **`2055.71 s`** | **`685.5 MB`** | **`0.6480 s`** (DDIM `0.6404 s` + VAE `0.0076 s`, `10.13 ms/img`) | `66.7579` |

**FID 演进曲线与四联对比：**

![FID 随样本数与累计训练时间变化曲线](reports/t6_cifar_ldm/assets/fid_curves.png)

![CIFAR-10 四联视觉对比](reports/t6_cifar_ldm/assets/comparison_4way.png)

---

## 5. 题目 7：`mini-ddpm-latent-ablation`（VAE Latent 压缩率消融）

复用题目 5 的两套冻结 VAE（`16×16×4` vs `8×8×4`）与题目 6 的 `ldm_f4_8x8x4` 结果，在等参数量（`12.85M` vs `12.46M`）、统一瓶颈分辨率（`4×4`）与统一 30,000 步训练预算（RTX 3090 + AMP `bf16`）下补齐 `ldm_f2_16x16x4` 对照实验。完整分析见 [reports/t7_latent_ablation/REPORT.md](reports/t7_latent_ablation/REPORT.md)。

### 5.1 复现命令

```bash
# 1. 本地 CPU 快速冒烟验证
python -m scripts.encode_latents --vae-ckpt runs/vae_f2_16x16x4/best.pt --output runs/latents_vae_f2_16x16x4_smoke.pt --smoke
python -m scripts.train_diffusion --config configs/ldm_f2_16x16x4.json --smoke
python -m scripts.eval_latent_ablation --smoke

# 2. 云端 GPU 正式编码、训练与消融评估（RTX 3090, AMP bf16）
python -m scripts.encode_latents --vae-ckpt runs/vae_f2_16x16x4/best.pt --output runs/latents_vae_f2_16x16x4_train.pt --amp --num-workers 4
python -m scripts.train_diffusion --config configs/ldm_f2_16x16x4.json --amp --num-workers 4
python -m scripts.eval_latent_ablation --amp --num-workers 4
```

### 5.2 核心实验结果速览（RTX 3090，30,000 步 / 50 步 DDIM）

| 模型 | Latent (压缩比) | VAE PSNR / SSIM | UNet 参数量 | 训练耗时 (30k) | 峰值显存 | FID (30k) | 采样耗时 (`bsz=64`) |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `ldm_f2_16x16x4` *(选定用于题目 8)* | `4×16×16` (`3.0×`) | `38.86 dB` / `0.9928` | `12,849,940` | `2766.64 s` | `1270.2 MB` | **33.3005** | `11.94 ms/img` |
| `ldm_f4_8x8x4` | `4×8×8` (`12.0×`) | `28.88 dB` / `0.9353` | `12,457,540` | **2055.71 s** | **685.5 MB** | `66.7579` | **10.13 ms/img** |
| *`ddpm_pixel_32x32`（题 6 基准）* | *`3×32×32` (`1.0×`)* | *—* | *`13,209,603`* | *`2287.25 s`* | *`2715.9 MB`* | *`30.7853`* | *`14.69 ms/img`* |

**FID 消融曲线与五联对比：**

![FID 随样本数与累计训练时间变化曲线](reports/t7_latent_ablation/assets/fid_ablation_curves.png)

![CIFAR-10 五联视觉对比](reports/t7_latent_ablation/assets/comparison_5way.png)
