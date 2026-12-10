from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

DEFAULT_DATA_DIR = Path(__file__).resolve().parents[3] / "_shared" / "datasets"


def denormalize(x: torch.Tensor) -> torch.Tensor:
    """Map image tensors from [-1, 1] back to [0, 1] for metrics and saving."""
    return ((x + 1.0) * 0.5).clamp(0.0, 1.0)


def get_cifar10_dataloaders(
    data_dir: str | Path | None = None,
    batch_size: int = 128,
    num_workers: int = 2,
    horizontal_flip: bool = True,
    download: bool = True,
    pin_memory: bool = False,
) -> tuple[DataLoader, DataLoader]:
    """Build CIFAR-10 train and test DataLoaders normalized to [-1, 1]."""
    root = Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR

    train_ops: list[transforms.Transform] = []
    if horizontal_flip:
        train_ops.append(transforms.RandomHorizontalFlip())
    train_ops.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]
    )
    train_transform = transforms.Compose(train_ops)
    test_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]
    )

    train_dataset = datasets.CIFAR10(
        root=str(root), train=True, transform=train_transform, download=download
    )
    test_dataset = datasets.CIFAR10(
        root=str(root), train=False, transform=test_transform, download=download
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )
    return train_loader, test_loader
