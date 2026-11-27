"""CIFAR-100 loading, splitting, augmentation, and metadata helpers."""

import json
from pathlib import Path
from typing import Dict, Tuple

import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms


MEAN = (0.5071, 0.4867, 0.4408)
STD = (0.2675, 0.2565, 0.2761)


def save_dataset_metadata(root: str, seed: int = 1337) -> Dict:
    root_path = Path(root)
    root_path.mkdir(parents=True, exist_ok=True)
    metadata = {
        "dataset": "CIFAR-100",
        "source": "torchvision.datasets.CIFAR100",
        "seed": seed,
        "train_size": 45000,
        "validation_size": 5000,
        "test_size": 10000,
        "num_classes": 100,
        "mean": MEAN,
        "std": STD,
        "train_transform": [
            "RandomCrop(32,padding=4)",
            "RandomHorizontalFlip",
            "ToTensor",
            "Normalize",
        ],
        "evaluation_transform": ["ToTensor", "Normalize"],
    }
    path = root_path / "dataset_metadata.json"
    path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def build_cifar100_loaders(
    data_root: str,
    batch_size: int = 128,
    num_workers: int = 4,
    seed: int = 1337,
) -> Tuple[DataLoader, DataLoader, DataLoader, Dict]:
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])

    full_train = datasets.CIFAR100(
        data_root, train=True, download=True, transform=train_transform)
    test_set = datasets.CIFAR100(
        data_root, train=False, download=True, transform=test_transform)

    generator = torch.Generator().manual_seed(seed)
    train_set, val_set = random_split(
        full_train, [45000, 5000], generator=generator)
    val_set.dataset = datasets.CIFAR100(
        data_root, train=True, download=False, transform=test_transform)

    train_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True, generator=generator)
    val_loader = DataLoader(
        val_set, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(
        test_set, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True)
    metadata = save_dataset_metadata(data_root, seed)
    return train_loader, val_loader, test_loader, metadata

