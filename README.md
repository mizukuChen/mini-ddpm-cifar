# mini-ddpm-cifar

基于 PyTorch 在 **CIFAR-10（$32\times 32\times 3$ RGB）** 上从零实现图像 VAE、潜空间扩散（LDM）、潜空间压缩率消融以及类别条件 Classifier-Free Guidance（CFG）生成模型（对应题目 5–8）。

| 题目 | 任务内容 | 状态 | 实验报告 |
| :---: | :--- | :---: | :--- |
| **题目 5** | `mini-ddpm-cifar-vae`：训练 $16\times16\times4$ 与 $8\times8\times4$ 纯卷积 VAE | ✅ 已完成 | [REPORT.md](reports/t5_cifar_vae/REPORT.md) |
| **题目 6** | `mini-ddpm-cifar-ldm`：比较像素空间扩散与潜空间扩散 | ⏳ 待完成 | — |
| **题目 7** | `mini-ddpm-latent-ablation`：比较不同 VAE latent 压缩率对扩散生成的影响 | ⏳ 待完成 | — |
| **题目 8** | `mini-ddpm-cifar-conditional`：CIFAR-10 10 类条件嵌入与 CFG 生成 | ⏳ 待完成 | — |

---

## 1. 项目目录结构

```text
mini-ddpm-cifar/
├── configs/                # 模型与训练配置（vae_f2_16x16x4.json, vae_f4_8x8x4.json 等）
├── src/
│   ├── data/               # cifar10.py：CIFAR-10 加载、[-1, 1] 归一化与反归一化
│   ├── models/             # vae.py：纯卷积 ResNet ConvVAE 与 ELBO 求和损失
│   ├── diffusion/          # 扩散调度与采样模块（题目 6–8 使用）
│   └── eval/               # image_metrics.py：批量 PSNR / SSIM 指标计算
├── scripts/                # 训练与评估入口（train_vae.py, eval_vae.py 等）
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
