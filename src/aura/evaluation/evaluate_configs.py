"""Evaluate configured subnetworks and export a JSON report."""

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from aura.datasets.cifar100 import build_cifar100_loaders
from aura.models.adaptive_supernetwork import AdaptiveSuperNetwork
from aura.evaluation.accuracy_report import classification_report
from aura.evaluation.benchmark_model import benchmark_config
from aura.quantization.quantization import quantize_dynamic_int8


def load_model(checkpoint, model_cfg, device):
    options = model_cfg["model"]
    model = AdaptiveSuperNetwork(
        num_classes=options["num_classes"],
        max_depth=options["max_depth"],
        max_channels=options["max_channels"],
        exit_depths=tuple(options["exit_depths"]),
    )
    payload = torch.load(checkpoint, map_location=device)
    state = payload.get("model_state", payload)
    model.load_state_dict(state)
    return model.eval().to(device)


@torch.inference_mode()
def evaluate(model, loader, device, depth, channels, threshold=1.0,
             max_batches=None):
    targets = []
    predictions = []
    for batch_index, (inputs, labels) in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        inputs = inputs.to(device)
        output = model(inputs, depth=depth, channels=channels)
        logits = output["logits"]
        predictions.extend(logits.argmax(1).cpu().tolist())
        targets.extend(labels.tolist())
    return classification_report(targets, predictions)


@torch.inference_mode()
def evaluate_early_exit(model, loader, device, thresholds, depth, channels,
                        max_batches=None):
    targets = []
    predictions = []
    selected_depths = []
    for batch_index, (inputs, labels) in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        inputs = inputs.to(device)
        output = model(inputs, depth=depth, channels=channels)
        batch_prediction = output["logits"].argmax(1)
        batch_depth = torch.full_like(batch_prediction, depth)
        for exit_depth in model.exit_depths:
            key = str(exit_depth)
            if key not in output["logits_by_exit"]:
                continue
            logits = output["logits_by_exit"][key]
            confidence, prediction = logits.softmax(1).max(1)
            threshold = float(thresholds.get(str(exit_depth),
                                             thresholds.get(exit_depth, 1.0)))
            exiting = confidence >= threshold
            not_already_exited = batch_depth == depth
            take_exit = exiting & not_already_exited
            batch_prediction = torch.where(take_exit, prediction, batch_prediction)
            batch_depth = torch.where(take_exit,
                                      torch.full_like(batch_depth, exit_depth),
                                      batch_depth)
        predictions.extend(batch_prediction.cpu().tolist())
        targets.extend(labels.tolist())
        selected_depths.extend(batch_depth.cpu().tolist())
    average_exit = sum(selected_depths) / max(1, len(selected_depths))
    report = classification_report(targets, predictions)
    report["average_exit_depth_proxy"] = average_exit
    report["full_depth"] = depth
    report["exit_depth_savings_proxy"] = 1.0 - average_exit / depth
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", default=str(ROOT / "data"))
    parser.add_argument("--model-config", type=Path, default=ROOT / "configs/model.yaml")
    parser.add_argument("--training-config", type=Path, default=ROOT / "configs/training.yaml")
    parser.add_argument("--output", type=Path, default=ROOT / "results/evaluation.json")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    max_batches = 1 if args.smoke else None
    eval_batch_size = 2 if args.smoke else args.batch_size
    benchmark_warmup = 1 if args.smoke else 5
    benchmark_repeats = 2 if args.smoke else 20

    model_cfg = yaml.safe_load(args.model_config.read_text(encoding="utf-8"))
    training_cfg = yaml.safe_load(args.training_config.read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    model = load_model(args.checkpoint, model_cfg, device)
    _, _, test_loader, metadata = build_cifar100_loaders(
        args.data_root, eval_batch_size, 0 if args.smoke else 4,
        training_cfg["training"]["seed"])

    report = {
        "dataset": metadata,
        "device": str(device),
        "precision": {},
        "configurations": {},
        "early_exit": {},
    }

    for name, cfg in model_cfg["configurations"].items():
        report["configurations"][name] = evaluate(
            model, test_loader, device, cfg["depth"], cfg["width"],
            max_batches=max_batches)
        report["configurations"][name]["benchmark"] = benchmark_config(
            model, cfg["depth"], cfg["width"], warmup=benchmark_warmup,
            repeats=benchmark_repeats,
            device=device)
        report["early_exit"][name] = evaluate_early_exit(
            model, test_loader, device,
            training_cfg["training"]["confidence_thresholds"],
            cfg["depth"], cfg["width"], max_batches=max_batches)

    fp32 = sum(p.numel() for p in model.parameters()) * 4
    report["precision"]["FP32"] = {
        "status": "tested",
        "model_bytes_fp32_parameters": fp32,
    }
    if device.type == "cuda":
        model_fp16 = model.half()
        report["precision"]["FP16"] = evaluate(
            model_fp16, test_loader, device,
            model_cfg["configurations"]["performance"]["depth"],
            model_cfg["configurations"]["performance"]["width"],
            max_batches=max_batches,
        )
    else:
        report["precision"]["FP16"] = {
            "status": "not-tested",
            "reason": "FP16 execution requires CUDA in this implementation",
        }

    int8_model = quantize_dynamic_int8(model)
    int8_report = evaluate(
        int8_model, test_loader, torch.device("cpu"), 12, 512,
        max_batches=max_batches)
    report["precision"]["INT8_dynamic"] = int8_report
    report["precision"]["INT8_dynamic"]["status"] = (
        "tested; Linear heads are dynamic-int8; convolutional weights remain FP32"
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["configurations"], indent=2))


if __name__ == "__main__":
    main()

