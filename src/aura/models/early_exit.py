"""Confidence-based early exit policy."""

import torch


class EarlyExitPolicy:
    def __init__(self, thresholds=None, minimum_depth: int = 3):
        self.thresholds = thresholds or {}
        self.minimum_depth = minimum_depth

    def route(self, logits: torch.Tensor, depth: int):
        probabilities = torch.softmax(logits, dim=-1)
        confidence, predictions = probabilities.max(dim=-1)
        threshold = float(self.thresholds.get(str(depth),
                                             self.thresholds.get(depth, 0.0)))
        should_exit = confidence >= threshold
        if depth <= self.minimum_depth:
            should_exit = torch.ones_like(should_exit, dtype=torch.bool)
        return predictions, confidence, should_exit

