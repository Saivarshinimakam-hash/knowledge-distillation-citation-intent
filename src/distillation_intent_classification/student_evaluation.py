"""Student-model validation and classification metrics."""

from __future__ import annotations

from typing import Any

import torch
from torch.utils.data import DataLoader


def classification_metrics(
    labels: list[int],
    predictions: list[int],
    class_names: list[str] | None = None,
) -> dict[str, Any]:
    """Compute fixed-label classification metrics without optional dependencies."""
    if len(labels) != len(predictions):
        raise ValueError("Labels and predictions must have equal lengths.")
    if not labels:
        raise ValueError("Cannot calculate metrics for an empty split.")
    class_count = len(class_names) if class_names else 3
    names = class_names or [str(index) for index in range(class_count)]
    if len(names) != class_count:
        raise ValueError("class_names must contain one name per class.")
    if any(label < 0 or label >= class_count for label in labels + predictions):
        raise ValueError("Labels and predictions must be valid class IDs.")

    confusion = [[0 for _ in range(class_count)] for _ in range(class_count)]
    for label, prediction in zip(labels, predictions):
        confusion[label][prediction] += 1

    per_class: dict[str, dict[str, float]] = {}
    precisions: list[float] = []
    recalls: list[float] = []
    f1_scores: list[float] = []
    for class_id, name in enumerate(names):
        true_positive = confusion[class_id][class_id]
        predicted_count = sum(confusion[row][class_id] for row in range(class_count))
        actual_count = sum(confusion[class_id])
        precision = true_positive / predicted_count if predicted_count else 0.0
        recall = true_positive / actual_count if actual_count else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
        per_class[name] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }
        precisions.append(precision)
        recalls.append(recall)
        f1_scores.append(f1)

    return {
        "accuracy": sum(confusion[index][index] for index in range(class_count))
        / len(labels),
        "macro_precision": sum(precisions) / class_count,
        "macro_recall": sum(recalls) / class_count,
        "macro_f1": sum(f1_scores) / class_count,
        "per_class": per_class,
        "confusion_matrix": confusion,
        "confusion_matrix_labels": names,
    }


@torch.inference_mode()
def evaluate_model(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    class_names: list[str] | None = None,
    mixed_precision: bool = False,
) -> dict[str, Any]:
    """Evaluate one split; callers supply validation or final test data explicitly."""
    model.eval()
    labels: list[int] = []
    predictions: list[int] = []
    use_amp = mixed_precision and device.type == "cuda"
    for batch in dataloader:
        model_inputs = {
            key: value.to(device)
            for key, value in batch.items()
            if key in ("input_ids", "attention_mask", "token_type_ids")
        }
        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=use_amp,
        ):
            logits = model(**model_inputs).logits
        predictions.extend(logits.argmax(dim=-1).cpu().tolist())
        labels.extend(batch["labels"].tolist())
    return classification_metrics(labels, predictions, class_names)
