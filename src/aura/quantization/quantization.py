"""Post-training and quantization-aware INT8 helpers."""

import copy

import torch
from torch.ao.quantization import (
    get_default_qconfig_mapping,
    prepare,
    convert,
)


def prepare_int8(model):
    """Prepare a model for static post-training quantization."""
    prepared = copy.deepcopy(model).cpu().eval()
    return prepare(prepared, mapping=get_default_qconfig_mapping())


def convert_int8(prepared):
    prepared.eval()
    return convert(prepared)


def quantization_aware_train(model):
    """Prepare a model for QAT; the caller owns the training loop."""
    from torch.ao.quantization import get_default_qat_qconfig_mapping
    qat = copy.deepcopy(model).train()
    return torch.ao.quantization.prepare_qat(
        qat, mapping=get_default_qat_qconfig_mapping())


def quantize_dynamic_int8(model):
    """Quantize supported nn.Linear heads dynamically; no conv weights are fabricated."""
    return torch.ao.quantization.quantize_dynamic(
        copy.deepcopy(model).cpu().eval(),
        {torch.nn.Linear},
        dtype=torch.qint8,
    )
