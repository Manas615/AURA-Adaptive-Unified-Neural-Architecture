"""Train the shared-weight adaptive supernetwork."""

import argparse
import copy
import json
import random
import sys
from pathlib import Path

import torch
import yaml
from torch import nn
from torch.optim import SGD
from torch.optim.lr_scheduler import CosineAnnealingLR

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from aura.datasets.cifar100 import build_cifar100_loaders
from aura.models.adaptive_supernetwork import AdaptiveSuperNetwork
from aura.training.distillation import distillation_loss


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def save_checkpoint(path: Path, model, optimizer, scheduler, epoch: int,
                    configs: dict, best_accuracy: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "configurations": configs,
        "best_accuracy": best_accuracy,
    }, path)


def configurations_for_epoch(epoch: int, stages: list) -> list:
    for stage in stages:
        if epoch < int(stage["epoch_end"]):
            return list(stage["configurations"])
    return list(stages[-1]["configurations"])


def validate(model, loader, device, configurations):
    model.eval()
    correct = {name: 0 for name in configurations}
    total = 0
    with torch.no_grad():
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)
            total += labels.size(0)
            for name, cfg in configurations.items():
                logits = model(inputs, cfg["depth"], cfg["width"])["logits"]
                correct[name] += (logits.argmax(1) == labels).sum().item()
    return {name: correct[name] / total for name in configurations}


def train(args):
    model_cfg = load_yaml(args.model_config)
    train_cfg = load_yaml(args.training_config)
    model_options = model_cfg["model"]
    all_configurations = model_cfg["configurations"]
    training_options = train_cfg["training"]
    seed_everything(training_options["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    smoke_batch_size = 2 if args.smoke else training_options["batch_size"]
    smoke_workers = 0 if args.smoke else training_options["num_workers"]
    train_loader, val_loader, _, metadata = build_cifar100_loaders(
        args.data_root,
        smoke_batch_size,
        smoke_workers,
        training_options["seed"],
    )
    model = AdaptiveSuperNetwork(
        num_classes=model_options["num_classes"],
        max_depth=model_options["max_depth"],
        max_channels=model_options["max_channels"],
        exit_depths=tuple(model_options["exit_depths"]),
    ).to(device)

    teacher = copy.deepcopy(model).eval()
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)

    optimizer = SGD(model.parameters(), lr=training_options["learning_rate"],
                    momentum=training_options["momentum"],
                    weight_decay=training_options["weight_decay"])
    scheduler = CosineAnnealingLR(optimizer, T_max=training_options["epochs"])

    start_epoch = 0
    best_accuracy = 0.0
    if args.resume and Path(args.resume).exists():
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        scheduler.load_state_dict(checkpoint["scheduler_state"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_accuracy = float(checkpoint["best_accuracy"])

    for epoch in range(start_epoch, training_options["epochs"]):
        names = configurations_for_epoch(
            epoch, training_options["progressive_stages"])
        if args.smoke:
            names = ["ultra-light"]
        active = {name: all_configurations[name] for name in names}
        model.train()
        running_loss = 0.0

        for step, (inputs, labels) in enumerate(train_loader):
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            total_loss = inputs.new_zeros(())

            with torch.no_grad():
                teacher_cfg = all_configurations[
                    "ultra-light" if args.smoke else "performance"]
                teacher_logits = teacher(
                    inputs,
                    teacher_cfg["depth"],
                    teacher_cfg["width"],
                )["logits"]

            for name, cfg in active.items():
                logits = model(inputs, cfg["depth"], cfg["width"])["logits"]
                total_loss = total_loss + distillation_loss(
                    logits,
                    teacher_logits,
                    labels,
                    training_options["temperature"],
                    training_options["distillation_alpha"],
                )

            total_loss = total_loss / len(active)
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            running_loss += total_loss.item()

            if args.smoke and step >= 1:
                break

        scheduler.step()
        accuracies = validate(model, val_loader, device, active)
        mean_accuracy = sum(accuracies.values()) / len(accuracies)
        print(json.dumps({
            "epoch": epoch,
            "train_loss": running_loss / max(1, len(train_loader)),
            "validation_accuracy": accuracies,
        }))

        save_checkpoint(
            args.checkpoint,
            model,
            optimizer,
            scheduler,
            epoch,
            all_configurations,
            max(best_accuracy, mean_accuracy),
        )
        if mean_accuracy > best_accuracy:
            best_accuracy = mean_accuracy
            torch.save({
                "model_state": model.state_dict(),
                "configurations": all_configurations,
                "metadata": metadata,
            }, args.best_checkpoint)

        if args.smoke:
            break

    torch.save(model.state_dict(), args.checkpoint.with_suffix(".weights.pt"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default=str(ROOT / "data"))
    parser.add_argument("--model-config", type=Path, default=ROOT / "configs/model.yaml")
    parser.add_argument("--training-config", type=Path, default=ROOT / "configs/training.yaml")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints/aura_phase1.pt")
    parser.add_argument("--best-checkpoint", type=Path, default=ROOT / "checkpoints/aura_phase1_best.pt")
    parser.add_argument("--resume")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    train(args)


