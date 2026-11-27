"""Per-class and aggregate classification metrics."""

from typing import Dict, Iterable

import numpy as np
import torch


def classification_report(targets: Iterable[int],
                          predictions: Iterable[int],
                          num_classes: int = 100) -> Dict:
    targets = np.asarray(list(targets), dtype=np.int64)
    predictions = np.asarray(list(predictions), dtype=np.int64)
    overall_accuracy = float((targets == predictions).mean())
    class_rows = []
    precision_sum = recall_sum = f1_sum = 0.0
    for class_id in range(num_classes):
        tp = int(((predictions == class_id) & (targets == class_id)).sum())
        fp = int(((predictions == class_id) & (targets != class_id)).sum())
        fn = int(((predictions != class_id) & (targets == class_id)).sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        precision_sum += precision
        recall_sum += recall
        f1_sum += f1
        class_rows.append({
            "class_id": class_id,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": int((targets == class_id).sum()),
        })
    return {
        "accuracy": overall_accuracy,
        "macro_precision": precision_sum / num_classes,
        "macro_recall": recall_sum / num_classes,
        "macro_f1": f1_sum / num_classes,
        "class_wise": class_rows,
    }

