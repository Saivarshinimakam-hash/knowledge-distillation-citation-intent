"""Reusable evaluation and inference measurement utilities."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
from numbers import Integral
from pathlib import Path
import time
from typing import Any

import torch

from distillation_intent_classification.teacher_trainer import (
    compute_classification_metrics,
)


MODEL_INPUT_COLUMNS = ("input_ids", "attention_mask", "token_type_ids")


def evaluate_classification(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    class_names: Sequence[str],
) -> dict[str, Any]:
    """Calculate accuracy, macro metrics, per-class results, and confusion matrix."""
    if isinstance(class_names, str) or not class_names:
        raise ValueError("class_names must contain at least one class name.")
    if any(not isinstance(name, str) or not name.strip() for name in class_names):
        raise ValueError("Every class name must be a non-empty string.")
    if len(set(class_names)) != len(class_names):
        raise ValueError("class_names must be unique.")

    def normalize_labels(labels: Sequence[int], name: str) -> list[int]:
        normalized = []
        for value in labels:
            if isinstance(value, bool) or not isinstance(value, Integral):
                raise TypeError(f"{name} must contain integer class IDs.")
            normalized.append(int(value))
        return normalized

    references = normalize_labels(y_true, "y_true")
    predictions = normalize_labels(y_pred, "y_pred")
    if len(references) != len(predictions):
        raise ValueError("y_true and y_pred must have equal lengths.")
    if not references:
        raise ValueError("Cannot calculate metrics for an empty evaluation set.")

    id_to_label = {index: name for index, name in enumerate(class_names)}
    return compute_classification_metrics(references, predictions, id_to_label)


def measure_model_size(
    model: torch.nn.Module,
    checkpoint_path: str | Path,
) -> dict[str, int | float]:
    """Report parameter counts and the total size of a checkpoint file or directory."""
    path = Path(checkpoint_path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint path does not exist: {path}")

    if path.is_file():
        checkpoint_files = [path]
    else:
        checkpoint_files = sorted(file for file in path.rglob("*") if file.is_file())
    if not checkpoint_files:
        raise ValueError(f"Checkpoint path contains no files: {path}")

    total_parameters = sum(parameter.numel() for parameter in model.parameters())
    trainable_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )
    checkpoint_size_bytes = sum(file.stat().st_size for file in checkpoint_files)
    return {
        "total_parameters": total_parameters,
        "trainable_parameters": trainable_parameters,
        "non_trainable_parameters": total_parameters - trainable_parameters,
        "checkpoint_file_count": len(checkpoint_files),
        "checkpoint_size_bytes": checkpoint_size_bytes,
        "checkpoint_size_mib": round(checkpoint_size_bytes / (1024**2), 3),
    }


def _next_batch(
    iterator: Iterator[Mapping[str, torch.Tensor]],
    dataloader: Iterable[Mapping[str, torch.Tensor]],
) -> tuple[Iterator[Mapping[str, torch.Tensor]], Mapping[str, torch.Tensor]]:
    try:
        return iterator, next(iterator)
    except StopIteration:
        iterator = iter(dataloader)
        try:
            return iterator, next(iterator)
        except StopIteration as error:
            raise ValueError("Cannot benchmark an empty dataloader.") from error


def _prepare_model_inputs(
    batch: Mapping[str, torch.Tensor],
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], int]:
    inputs = {}
    for column in MODEL_INPUT_COLUMNS:
        if column in batch:
            value = batch[column]
            if not isinstance(value, torch.Tensor):
                raise TypeError(f"Dataloader field {column!r} must be a tensor.")
            inputs[column] = value.to(device)
    if "input_ids" not in inputs or "attention_mask" not in inputs:
        raise ValueError("Dataloader batches must contain input_ids and attention_mask.")
    if inputs["input_ids"].ndim < 1:
        raise ValueError("input_ids must have a batch dimension.")
    return inputs, int(inputs["input_ids"].shape[0])


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def benchmark_latency(
    model: torch.nn.Module,
    dataloader: Iterable[Mapping[str, torch.Tensor]],
    device: torch.device | str,
    batch_size: int = 1,
    warmup: int = 50,
    repeats: int = 500,
) -> dict[str, Any]:
    """Measure model-forward latency; batch loading and device transfer are excluded."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")
    if warmup < 0:
        raise ValueError("warmup cannot be negative.")
    if repeats <= 0:
        raise ValueError("repeats must be positive.")

    target_device = torch.device(device)
    if target_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA benchmarking was requested but CUDA is unavailable.")

    model_device = None
    for tensor in (*model.parameters(), *model.buffers()):
        model_device = tensor.device
        break
    if model_device is not None and model_device != target_device:
        raise ValueError(
            f"Model is on {model_device}, but benchmark device is {target_device}."
        )

    iterator = iter(dataloader)
    original_training_state = model.training
    latencies_ms: list[float] = []
    examples_processed = 0
    model.eval()
    try:
        with torch.inference_mode():
            for _ in range(warmup):
                iterator, batch = _next_batch(iterator, dataloader)
                inputs, _ = _prepare_model_inputs(batch, target_device)
                model(**inputs)
                _synchronize(target_device)

            for _ in range(repeats):
                iterator, batch = _next_batch(iterator, dataloader)
                inputs, actual_batch_size = _prepare_model_inputs(batch, target_device)
                _synchronize(target_device)
                started = time.perf_counter()
                model(**inputs)
                _synchronize(target_device)
                latencies_ms.append((time.perf_counter() - started) * 1000.0)
                examples_processed += actual_batch_size
    finally:
        model.train(original_training_state)

    ordered_latencies = sorted(latencies_ms)
    p95_index = max(0, (95 * len(ordered_latencies) + 99) // 100 - 1)
    total_seconds = sum(latencies_ms) / 1000.0
    return {
        "device": str(target_device),
        "batch_size": batch_size,
        "warmup_iterations": warmup,
        "timed_iterations": repeats,
        "examples_processed": examples_processed,
        "average_latency_ms": sum(latencies_ms) / len(latencies_ms),
        "median_latency_ms": ordered_latencies[len(ordered_latencies) // 2]
        if len(ordered_latencies) % 2
        else (
            ordered_latencies[len(ordered_latencies) // 2 - 1]
            + ordered_latencies[len(ordered_latencies) // 2]
        )
        / 2,
        "p95_latency_ms": ordered_latencies[p95_index],
        "throughput_examples_per_second": examples_processed / total_seconds,
        "measurement_scope": "model forward pass; batch loading and device transfer excluded",
    }
