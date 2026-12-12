"""Train an independent CIFAR-10 classifier and evaluate conditional LDM samples."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.models import resnet18
from torchvision.utils import save_image

from scripts.eval_ldm import load_diffusion_ema_checkpoint
from src.data import decode_scaled_latents, denormalize, load_frozen_vae


CIFAR10_CLASSES = (
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
)


def make_classifier() -> nn.Module:
    model = resnet18(num_classes=len(CIFAR10_CLASSES))
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    return model


def classifier_batches(data_dir: Path, batch_size: int, training: bool, cuda: bool) -> DataLoader:
    operations = [transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip()] if training else []
    operations.extend([transforms.ToTensor(), transforms.Normalize((0.5,) * 3, (0.5,) * 3)])
    dataset = datasets.CIFAR10(
        root=data_dir, train=training, transform=transforms.Compose(operations), download=False,
    )
    if tuple(dataset.classes) != CIFAR10_CLASSES:
        raise ValueError(f"Unexpected CIFAR-10 class order: {dataset.classes}")
    workers = 4 if cuda else 0
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=training, num_workers=workers,
        persistent_workers=workers > 0, pin_memory=cuda,
    )


def train_classifier(data_dir: Path, output: Path, device: torch.device, epochs: int, seed: int) -> None:
    torch.manual_seed(seed)
    cuda = device.type == "cuda"
    model = make_classifier().to(device, memory_format=torch.channels_last)
    train_loader = classifier_batches(data_dir, 256, True, cuda)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=cuda)
    start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = torch.zeros((), device=device)
        for images, labels in train_loader:
            images = images.to(device, memory_format=torch.channels_last, non_blocking=cuda)
            labels = labels.to(device, non_blocking=cuda)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=cuda):
                loss = nn.functional.cross_entropy(model(images), labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += loss.detach() * labels.numel()
        scheduler.step()
        mean_loss = loss_sum.item() / len(train_loader.dataset)
        print(f"Classifier epoch {epoch}/{epochs} | loss={mean_loss:.4f} | elapsed={time.perf_counter() - start:.1f}s")
    torch.save({
        "state_dict": model.state_dict(), "epochs": epochs, "seed": seed,
        "train_seconds": time.perf_counter() - start, "class_names": CIFAR10_CLASSES,
    }, output)


def classification_metrics(targets: torch.Tensor, predictions: torch.Tensor) -> dict:
    count = len(CIFAR10_CLASSES)
    confusion = torch.bincount(targets * count + predictions, minlength=count**2).view(count, count)
    return {
        "accuracy": confusion.diag().sum().item() / len(targets),
        "per_class_accuracy": dict(zip(CIFAR10_CLASSES, (confusion.diag() / confusion.sum(dim=1)).tolist())),
        "confusion_matrix": confusion.tolist(),
    }


def save_failures(
    images: torch.Tensor, targets: torch.Tensor, predictions: torch.Tensor, output: Path,
) -> list[dict]:
    errors = torch.bincount(
        (targets * 10 + predictions)[targets != predictions], minlength=100,
    )
    pairs = errors.nonzero().flatten().tolist()
    pairs.sort(key=lambda pair: (-int(errors[pair]), pair))
    manifest = []
    for pair in pairs[:3]:
        target, predicted = divmod(pair, 10)
        indices = ((targets == target) & (predictions == predicted)).nonzero().flatten()[:8]
        filename = f"failure_{CIFAR10_CLASSES[target]}_as_{CIFAR10_CLASSES[predicted]}.png"
        save_image(images[indices], output / filename, nrow=8)
        manifest.append({
            "target": CIFAR10_CLASSES[target], "prediction": CIFAR10_CLASSES[predicted],
            "count": int(errors[pair]), "sample_indices": indices.tolist(), "image": filename,
        })
    return manifest


@torch.inference_mode()
def evaluate(args: argparse.Namespace, device: torch.device, classifier_path: Path) -> None:
    classifier = make_classifier().to(device, memory_format=torch.channels_last)
    weights = torch.load(classifier_path, map_location=device, weights_only=True)
    if tuple(weights["class_names"]) != CIFAR10_CLASSES:
        raise ValueError("Classifier class order does not match CIFAR-10.")
    classifier.load_state_dict(weights["state_dict"])
    classifier.eval()

    def predict(images: torch.Tensor, pixel_range_01: bool = False) -> torch.Tensor:
        images = images.to(device, memory_format=torch.channels_last)
        if pixel_range_01:
            images = images * 2.0 - 1.0
        return classifier(images).argmax(dim=1).cpu()

    target_parts, prediction_parts = [], []
    for images, targets in classifier_batches(args.data_dir, 256, False, device.type == "cuda"):
        target_parts.append(targets)
        prediction_parts.append(predict(images))
    real_metrics = classification_metrics(torch.cat(target_parts), torch.cat(prediction_parts))
    print(f"Classifier real CIFAR-10 test accuracy: {real_metrics['accuracy']:.2%}")

    model, diffusion, checkpoint = load_diffusion_ema_checkpoint(args.checkpoint, device)
    if model.num_classes != len(CIFAR10_CLASSES):
        raise ValueError("The diffusion checkpoint must be conditioned on 10 classes.")
    vae, _ = load_frozen_vae(args.vae_checkpoint, device)
    shape = (model.in_channels, model.image_size, model.image_size)
    rng = torch.Generator().manual_seed(args.seed)
    targets = torch.arange(10).repeat(args.per_class)
    noise = torch.randn(len(targets), *shape, generator=rng)
    switch_targets = torch.arange(10).repeat(4)
    switch_noise = torch.randn(4, *shape, generator=rng).repeat_interleave(10, dim=0)

    def generate(initial_noise: torch.Tensor, labels: torch.Tensor, strength: float) -> torch.Tensor:
        batches = []
        for batch_noise, batch_labels in zip(initial_noise.split(args.batch_size), labels.split(args.batch_size)):
            latent = diffusion.sample_ddim(
                model=model, device=device, x_T=batch_noise, y=batch_labels,
                num_steps=args.ddim_steps, eta=0.0, cfg_scale=strength, amp=device.type == "cuda",
            )
            images = decode_scaled_latents(vae, latent, checkpoint["scale_factor"])
            if not torch.isfinite(images).all():
                raise RuntimeError(f"Nonfinite decoded images at CFG scale {strength:g}.")
            batches.append(denormalize(images).cpu())
        return torch.cat(batches)

    summary = {
        "class_names": CIFAR10_CLASSES, "checkpoint_step": checkpoint["step"],
        "seed": args.seed, "per_class": args.per_class, "batch_size": args.batch_size,
        "ddim_steps": args.ddim_steps, "ddim_timesteps": diffusion.get_ddim_timesteps(args.ddim_steps),
        "eta": 0.0, "device": str(device),
        "classifier_epochs": weights["epochs"], "classifier_train_seconds": weights["train_seconds"],
        "real_test": real_metrics, "cfg": [],
    }
    for strength in args.scales:
        output = args.output / f"cfg_{strength:g}"
        output.mkdir(exist_ok=True)
        start = time.perf_counter()
        images = generate(noise, targets, strength)
        sample_seconds = time.perf_counter() - start
        predictions = torch.cat([predict(batch, pixel_range_01=True) for batch in images.split(256)])
        metrics = classification_metrics(targets, predictions)
        save_image(images[:80], output / "uncurated.png", nrow=10)
        save_image(generate(switch_noise, switch_targets, strength), output / "class_switch.png", nrow=10)
        failures = save_failures(images, targets, predictions, output)
        summary["cfg"].append({
            "scale": strength, "samples": len(targets), "sample_seconds": sample_seconds,
            **metrics, "failures_for_review": failures,
        })
        print(f"CFG {strength:g} | accuracy={metrics['accuracy']:.2%} | sampling+decode={sample_seconds:.1f}s")
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--vae-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--classifier", type=Path, help="Reuse an existing independent classifier.")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--per-class", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--ddim-steps", type=int, default=50)
    parser.add_argument("--scales", type=float, nargs="+", default=[1.0, 2.0, 4.0])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if min(args.epochs, args.per_class, args.batch_size, args.ddim_steps) < 1:
        parser.error("Epoch, sample, batch and step counts must be positive.")
    for path in (args.checkpoint, args.vae_checkpoint):
        if not path.is_file():
            parser.error(f"Missing checkpoint: {path}")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable.")
    args.output.mkdir(parents=True, exist_ok=True)
    classifier_path = args.classifier or args.output / "classifier.pt"
    if args.classifier is None:
        if classifier_path.exists():
            parser.error("Output already has a classifier. Pass it using --classifier to reuse it.")
        train_classifier(args.data_dir, classifier_path, device, args.epochs, args.seed)
    evaluate(args, device, classifier_path)


if __name__ == "__main__":
    main()
