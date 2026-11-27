"""Static-quantization calibration helpers."""

import torch


@torch.no_grad()
def collect_calibration(model, dataloader, device, depth=12, width=512,
                        max_batches=100):
    model.eval()
    model.to(device)
    with torch.no_grad():
        for index, (inputs, _) in enumerate(dataloader):
            if index >= max_batches:
                break
            model(inputs.to(device), depth=depth, channels=width)

