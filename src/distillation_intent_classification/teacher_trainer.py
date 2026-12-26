"""PyTorch fine-tuning utilities for the SciBERT teacher model."""

from __future__ import annotations

from contextlib import nullcontext
import json
import logging
import math
import platform
import random
import time
from pathlib import Path
from typing import Any, Sequence

import datasets
import numpy as np
import torch
from datasets import ClassLabel, DatasetDict, load_from_disk
from torch.nn import functional as F
from torch.utils.data import DataLoader
import transformers
from transformers import AutoModelForSequenceClassification, AutoTokenizer


LOGGER = logging.getLogger(__name__)
TOKEN_COLUMNS = ("input_ids", "attention_mask", "token_type_ids")


def read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise FileNotFoundError(f"Configuration file not found: {path}") from error
    except json.JSONDecodeError as error:
        raise ValueError(f"Configuration file is not valid JSON: {path}") from error
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}.")
    return value


def write_json_atomic(value: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(path.name + ".tmp")
    temporary_path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary_path.replace(path)


def set_random_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def validate_processed_dataset(
    dataset: DatasetDict,
    data_config: dict[str, Any],
    teacher_config: dict[str, Any],
) -> dict[int, str]:
    expected_splits = data_config["dataset"]["expected_splits"]
    if list(dataset.keys()) != expected_splits:
        raise ValueError(
            f"Expected splits {expected_splits}, received {list(dataset.keys())}."
        )

    text_column = data_config["text_column"]
    label_column = data_config["label_column"]
    max_length = data_config["max_sequence_length"]
    classes = teacher_config["classes"]
    expected_label_to_id = {
        item["dataset_label"]: item["id"] for item in classes
    }
    if sorted(expected_label_to_id.values()) != list(range(len(classes))):
        raise ValueError("Class IDs must be contiguous and start at zero.")

    label_feature = dataset["train"].features.get(label_column)
    if not isinstance(label_feature, ClassLabel):
        raise TypeError(
            f"Expected {label_column!r} to be a ClassLabel feature, "
            f"got {type(label_feature).__name__}."
        )
    actual_label_to_id = {
        name.lower(): label_id
        for label_id, name in enumerate(label_feature.names)
    }
    if actual_label_to_id != expected_label_to_id:
        raise ValueError(
            f"Dataset label mapping {actual_label_to_id} does not match "
            f"teacher configuration {expected_label_to_id}."
        )

    expected_sizes = teacher_config["expected_split_sizes"]
    id_to_label = {
        item["id"]: item["display_name"] for item in classes
    }
    for split_name, split in dataset.items():
        expected_size = expected_sizes.get(split_name)
        if expected_size is None or len(split) != expected_size:
            raise ValueError(
                f"Unexpected size for {split_name!r}: {len(split)} "
                f"(expected {expected_size})."
            )
        required_columns = {text_column, label_column, "input_ids", "attention_mask"}
        missing_columns = required_columns.difference(split.column_names)
        if missing_columns:
            raise ValueError(
                f"Split {split_name!r} is missing columns: {sorted(missing_columns)}."
            )

        for row_index, row in enumerate(split):
            if len(row["input_ids"]) != max_length:
                raise ValueError(
                    f"{split_name}[{row_index}] input_ids length is not {max_length}."
                )
            if len(row["attention_mask"]) != max_length:
                raise ValueError(
                    f"{split_name}[{row_index}] attention_mask length is not "
                    f"{max_length}."
                )
            if "token_type_ids" in split.column_names and len(
                row["token_type_ids"]
            ) != max_length:
                raise ValueError(
                    f"{split_name}[{row_index}] token_type_ids length is not "
                    f"{max_length}."
                )
            if row[label_column] not in id_to_label:
                raise ValueError(
                    f"Invalid label ID {row[label_column]} in "
                    f"{split_name}[{row_index}]."
                )
    return id_to_label


def collate_classification_batch(
    examples: Sequence[dict[str, Any]],
    label_column: str = "label",
) -> dict[str, torch.Tensor]:
    if not examples:
        raise ValueError("Cannot collate an empty batch.")
    batch = {
        key: torch.tensor([example[key] for example in examples], dtype=torch.long)
        for key in TOKEN_COLUMNS
        if key in examples[0]
    }
    if "input_ids" not in batch or "attention_mask" not in batch:
        raise ValueError("Each example must contain input_ids and attention_mask.")
    batch["labels"] = torch.tensor(
        [example[label_column] for example in examples],
        dtype=torch.long,
    )
    return batch


def linear_warmup_decay_factor(
    current_step: int,
    warmup_steps: int,
    total_steps: int,
) -> float:
    if total_steps <= 0:
        raise ValueError("total_steps must be positive.")
    if current_step < warmup_steps:
        return float(current_step + 1) / max(1, warmup_steps)
    decay_steps = max(1, total_steps - warmup_steps)
    return max(0.0, float(total_steps - current_step) / decay_steps)


def should_select_checkpoint(
    candidate_macro_f1: float,
    best_macro_f1: float,
) -> bool:
    return candidate_macro_f1 > best_macro_f1


def compute_classification_metrics(
    references: Sequence[int],
    predictions: Sequence[int],
    id_to_label: dict[int, str],
) -> dict[str, Any]:
    if len(references) != len(predictions):
        raise ValueError("References and predictions must have equal lengths.")
    if not references:
        raise ValueError("Cannot calculate metrics for an empty evaluation set.")
    class_ids = sorted(id_to_label)
    if class_ids != list(range(len(class_ids))):
        raise ValueError("Metric class IDs must be contiguous and start at zero.")

    confusion = [[0 for _ in class_ids] for _ in class_ids]
    for reference, prediction in zip(references, predictions):
        if reference not in id_to_label or prediction not in id_to_label:
            raise ValueError(
                f"Unexpected class ID in evaluation: true={reference}, "
                f"predicted={prediction}."
            )
        confusion[reference][prediction] += 1

    per_class: dict[str, dict[str, float | int]] = {}
    precision_values = []
    recall_values = []
    f1_values = []
    for class_id in class_ids:
        true_positive = confusion[class_id][class_id]
        predicted_count = sum(confusion[row][class_id] for row in class_ids)
        support = sum(confusion[class_id])
        precision = true_positive / predicted_count if predicted_count else 0.0
        recall = true_positive / support if support else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
        precision_values.append(precision)
        recall_values.append(recall)
        f1_values.append(f1)
        per_class[id_to_label[class_id]] = {
            "precision": round(precision, 6),
            "recall": round(recall, 6),
            "f1": round(f1, 6),
            "support": support,
        }

    accuracy = sum(confusion[index][index] for index in class_ids) / len(references)
    macro_precision = sum(precision_values) / len(class_ids)
    macro_recall = sum(recall_values) / len(class_ids)
    macro_f1 = sum(f1_values) / len(class_ids)
    weighted_precision = sum(
        precision_values[index] * sum(confusion[index])
        for index in class_ids
    ) / len(references)
    weighted_recall = sum(
        recall_values[index] * sum(confusion[index])
        for index in class_ids
    ) / len(references)
    weighted_f1 = sum(
        f1_values[index] * sum(confusion[index])
        for index in class_ids
    ) / len(references)

    classification_report = dict(per_class)
    classification_report["accuracy"] = round(accuracy, 6)
    classification_report["macro avg"] = {
        "precision": round(macro_precision, 6),
        "recall": round(macro_recall, 6),
        "f1": round(macro_f1, 6),
        "support": len(references),
    }
    classification_report["weighted avg"] = {
        "precision": round(weighted_precision, 6),
        "recall": round(weighted_recall, 6),
        "f1": round(weighted_f1, 6),
        "support": len(references),
    }

    return {
        "accuracy": round(accuracy, 6),
        "macro_precision": round(macro_precision, 6),
        "macro_recall": round(macro_recall, 6),
        "macro_f1": round(macro_f1, 6),
        "_macro_f1_unrounded": macro_f1,
        "per_class": per_class,
        "confusion_matrix": confusion,
        "confusion_matrix_labels": [id_to_label[class_id] for class_id in class_ids],
        "classification_report": classification_report,
    }


def _autocast_context(device: torch.device, use_fp16: bool):
    if device.type == "cuda" and use_fp16:
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return nullcontext()


def _move_batch(
    batch: dict[str, torch.Tensor],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    return {
        key: value.to(device, non_blocking=device.type == "cuda")
        for key, value in batch.items()
    }


def evaluate_model(
    model: torch.nn.Module,
    data_loader: DataLoader,
    device: torch.device,
    id_to_label: dict[int, str],
    use_fp16: bool,
) -> dict[str, Any]:
    model.eval()
    references: list[int] = []
    predictions: list[int] = []
    try:
        with torch.inference_mode():
            for batch in data_loader:
                batch = _move_batch(batch, device)
                labels = batch.pop("labels")
                with _autocast_context(device, use_fp16):
                    logits = model(**batch).logits
                predictions.extend(logits.argmax(dim=-1).cpu().tolist())
                references.extend(labels.cpu().tolist())
    except torch.cuda.OutOfMemoryError as error:
        if device.type == "cuda":
            torch.cuda.empty_cache()
        raise RuntimeError(
            "GPU ran out of memory during evaluation. Reduce "
            "evaluation_batch_size and rerun with a fresh output directory."
        ) from error
    return compute_classification_metrics(references, predictions, id_to_label)


def _create_data_loader(
    split,
    batch_size: int,
    shuffle: bool,
    seed: int,
    num_workers: int,
    device: torch.device,
) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        split,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator if shuffle else None,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        collate_fn=collate_classification_batch,
    )


def _train_one_epoch(
    model: torch.nn.Module,
    data_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    use_fp16: bool,
    gradient_accumulation_steps: int,
    max_gradient_norm: float,
) -> float:
    model.train()
    optimizer.zero_grad(set_to_none=True)
    total_loss = 0.0
    total_examples = 0
    number_of_batches = len(data_loader)

    for batch_index, batch in enumerate(data_loader):
        batch = _move_batch(batch, device)
        labels = batch.pop("labels")
        batch_size = labels.shape[0]
        group_start = (batch_index // gradient_accumulation_steps) * (
            gradient_accumulation_steps
        )
        current_group_size = min(
            gradient_accumulation_steps,
            number_of_batches - group_start,
        )
        try:
            with _autocast_context(device, use_fp16):
                logits = model(**batch).logits
                loss = F.cross_entropy(logits, labels)
            scaler.scale(loss / current_group_size).backward()
        except torch.cuda.OutOfMemoryError as error:
            optimizer.zero_grad(set_to_none=True)
            if device.type == "cuda":
                torch.cuda.empty_cache()
            raise RuntimeError(
                "GPU ran out of memory during training. Lower train_batch_size "
                "or enable a smaller batch with gradient accumulation, then use "
                "a fresh output directory."
            ) from error

        total_loss += float(loss.detach()) * batch_size
        total_examples += batch_size
        end_of_group = (
            (batch_index + 1) % gradient_accumulation_steps == 0
            or batch_index + 1 == number_of_batches
        )
        if end_of_group:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_gradient_norm)
            old_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if not scaler.is_enabled() or scaler.get_scale() >= old_scale:
                scheduler.step()
            optimizer.zero_grad(set_to_none=True)

    if total_examples == 0:
        raise ValueError("Training split produced no batches.")
    return total_loss / total_examples


def _runtime_information(device: torch.device) -> dict[str, Any]:
    information: dict[str, Any] = {
        "python": platform.python_version(),
        "pytorch": torch.__version__,
        "transformers": transformers.__version__,
        "datasets": datasets.__version__,
        "device": str(device),
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
    }
    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        free_bytes, total_bytes = torch.cuda.mem_get_info(device)
        information.update(
            {
                "gpu_name": properties.name,
                "gpu_total_memory_gb": round(total_bytes / (1024**3), 3),
                "gpu_free_memory_at_start_gb": round(free_bytes / (1024**3), 3),
            }
        )
    else:
        information["gpu_name"] = None
    return information


def _validate_output_paths(
    artifact_dir: Path,
    history_path: Path,
    metrics_path: Path,
) -> None:
    if artifact_dir.exists() and any(artifact_dir.iterdir()):
        raise FileExistsError(
            f"Artifact directory is not empty: {artifact_dir}. "
            "Choose a new output directory to avoid overwriting an earlier run."
        )
    for path in (history_path, metrics_path):
        if path.exists():
            raise FileExistsError(
                f"Output file already exists: {path}. "
                "Choose a new output path to preserve the earlier result."
            )


def train_teacher(
    project_root: Path,
    teacher_config_path: Path,
    dataset_dir_override: Path | None = None,
) -> dict[str, Any]:
    """Fine-tune SciBERT, select on validation macro-F1, then evaluate test once."""
    project_root = Path(project_root).resolve()
    teacher_config_path = Path(teacher_config_path)
    if not teacher_config_path.is_absolute():
        teacher_config_path = project_root / teacher_config_path
    teacher_config = read_json(teacher_config_path)

    data_config_path = project_root / teacher_config["data_config_path"]
    data_config = read_json(data_config_path)
    if teacher_config["seed"] != data_config["seed"]:
        raise ValueError("Teacher and data preparation random seeds must match.")
    if teacher_config["model_revision"] != data_config["tokenizer"]["revision"]:
        raise ValueError(
            "Teacher model revision must match the pinned SciBERT tokenizer revision."
        )
    if teacher_config["model_repository"] != data_config["tokenizer"]["repository"]:
        raise ValueError(
            "Teacher model repository must match the pinned SciBERT tokenizer."
        )
    if teacher_config["training"]["loss"] != "cross_entropy":
        raise ValueError("This trainer currently supports standard cross-entropy only.")
    if teacher_config["training"]["class_weighting"]:
        raise ValueError("Class weighting is intentionally disabled for this baseline.")
    if teacher_config["training"]["oversampling"]:
        raise ValueError("Oversampling is intentionally disabled for this baseline.")
    if teacher_config["training"]["early_stopping"]:
        raise ValueError("Early stopping is not implemented in this trainer.")

    seed = teacher_config["seed"]
    set_random_seed(seed)

    if dataset_dir_override is None:
        dataset_dir_override = teacher_config.get("dataset_dir_override")
    dataset_dir = Path(
        dataset_dir_override
        if dataset_dir_override is not None
        else data_config["processed_dataset_dir"]
    )
    if not dataset_dir.is_absolute():
        dataset_dir = project_root / dataset_dir
    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"Processed dataset directory not found: {dataset_dir}")

    dataset = load_from_disk(str(dataset_dir))
    if not isinstance(dataset, DatasetDict):
        raise TypeError(
            f"Expected a saved DatasetDict at {dataset_dir}, "
            f"got {type(dataset).__name__}."
        )
    id_to_label = validate_processed_dataset(dataset, data_config, teacher_config)

    outputs = teacher_config["outputs"]
    artifact_dir = project_root / outputs["artifact_dir"]
    history_path = project_root / outputs["training_history_file"]
    metrics_path = project_root / outputs["metrics_file"]
    _validate_output_paths(artifact_dir, history_path, metrics_path)

    training = teacher_config["training"]
    if training["require_cuda"] and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is required by this configuration, but PyTorch cannot see a GPU."
        )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    runtime = _runtime_information(device)
    if device.type == "cuda":
        minimum_free = training["minimum_free_gpu_memory_gb"]
        if runtime["gpu_free_memory_at_start_gb"] < minimum_free:
            raise RuntimeError(
                f"Only {runtime['gpu_free_memory_at_start_gb']:.2f} GB of GPU memory "
                f"is free; at least {minimum_free:.2f} GB is required by this "
                "configuration. Free GPU memory or lower the batch sizes."
            )

    use_fp16 = device.type == "cuda" and training["mixed_precision"] == "fp16"
    if training["mixed_precision"] not in ("fp16", "none"):
        raise ValueError("mixed_precision must be either 'fp16' or 'none'.")
    tokenizer = AutoTokenizer.from_pretrained(
        teacher_config["model_repository"],
        revision=teacher_config["model_revision"],
        use_fast=True,
    )
    model_kwargs = {
        "num_labels": len(id_to_label),
        "label2id": {
            item["display_name"]: item["id"] for item in teacher_config["classes"]
        },
        "id2label": id_to_label,
    }
    try:
        model = AutoModelForSequenceClassification.from_pretrained(
            teacher_config["model_repository"],
            revision=teacher_config["model_revision"],
            **model_kwargs,
        )
        model.to(device)
    except torch.cuda.OutOfMemoryError as error:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        raise RuntimeError(
            "GPU ran out of memory while loading SciBERT. Free GPU memory or "
            "use a smaller model batch configuration."
        ) from error

    train_loader = _create_data_loader(
        dataset["train"],
        batch_size=training["train_batch_size"],
        shuffle=True,
        seed=seed,
        num_workers=training["num_workers"],
        device=device,
    )
    validation_loader = _create_data_loader(
        dataset["validation"],
        batch_size=training["evaluation_batch_size"],
        shuffle=False,
        seed=seed,
        num_workers=training["num_workers"],
        device=device,
    )
    optimizer_steps_per_epoch = math.ceil(
        len(train_loader) / training["gradient_accumulation_steps"]
    )
    total_optimizer_steps = optimizer_steps_per_epoch * training["epochs"]
    warmup_steps = int(total_optimizer_steps * training["warmup_ratio"])
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=training["learning_rate"],
        weight_decay=training["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step: linear_warmup_decay_factor(
            step,
            warmup_steps,
            total_optimizer_steps,
        ),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

    artifact_dir.mkdir(parents=True, exist_ok=True)
    resolved_configuration = {
        "teacher_config": teacher_config,
        "data_config": {
            "dataset": data_config["dataset"],
            "text_column": data_config["text_column"],
            "label_column": data_config["label_column"],
            "max_sequence_length": data_config["max_sequence_length"],
        },
        "dataset_path": str(dataset_dir),
        "label_mapping": {
            str(item["id"]): {
                "dataset_label": item["dataset_label"],
                "display_name": item["display_name"],
            }
            for item in teacher_config["classes"]
        },
        "optimizer_steps_per_epoch": optimizer_steps_per_epoch,
        "total_optimizer_steps": total_optimizer_steps,
        "warmup_steps": warmup_steps,
        "model_parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "runtime": runtime,
        "source_data_limitations": teacher_config["source_data_limitations"],
        "test_set_policy": (
            "The test split is evaluated only after the best validation-macro-F1 "
            "checkpoint is selected and reloaded."
        ),
    }
    write_json_atomic(
        resolved_configuration,
        artifact_dir / "training_config.json",
    )

    history: dict[str, Any] = {
        "epochs": [],
        "best_epoch": None,
        "best_validation_macro_f1": None,
        "total_training_seconds": None,
    }
    best_validation_macro_f1 = float("-inf")
    best_epoch = None
    checkpoint_dir = artifact_dir / "best_model"
    training_start = time.perf_counter()
    LOGGER.info(
        "Training SciBERT on %s using %s; %d examples, batch=%d, "
        "gradient accumulation=%d, effective batch=%d, fp16=%s",
        device,
        runtime.get("gpu_name", "CPU"),
        len(dataset["train"]),
        training["train_batch_size"],
        training["gradient_accumulation_steps"],
        training["train_batch_size"] * training["gradient_accumulation_steps"],
        use_fp16,
    )

    for epoch_index in range(training["epochs"]):
        epoch_start = time.perf_counter()
        train_loss = _train_one_epoch(
            model=model,
            data_loader=train_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            device=device,
            use_fp16=use_fp16,
            gradient_accumulation_steps=training[
                "gradient_accumulation_steps"
            ],
            max_gradient_norm=training["max_gradient_norm"],
        )
        validation_metrics = evaluate_model(
            model,
            validation_loader,
            device,
            id_to_label,
            use_fp16,
        )
        validation_macro_f1 = validation_metrics.pop("_macro_f1_unrounded")
        epoch_duration = time.perf_counter() - epoch_start
        is_best = should_select_checkpoint(
            validation_macro_f1,
            best_validation_macro_f1,
        )
        if is_best:
            best_validation_macro_f1 = validation_macro_f1
            best_epoch = epoch_index + 1
            model.save_pretrained(checkpoint_dir, safe_serialization=True)
            tokenizer.save_pretrained(checkpoint_dir)
            LOGGER.info(
                "Saved new best checkpoint at epoch %d (validation macro-F1 %.6f)",
                best_epoch,
                best_validation_macro_f1,
            )

        history["epochs"].append(
            {
                "epoch": epoch_index + 1,
                "training_loss": round(train_loss, 6),
                "learning_rate": scheduler.get_last_lr()[0],
                "duration_seconds": round(epoch_duration, 3),
                "validation_metrics": validation_metrics,
                "selected_as_best": is_best,
            }
        )
        history["best_epoch"] = best_epoch
        history["best_validation_macro_f1"] = round(
            best_validation_macro_f1,
            6,
        )
        history["elapsed_training_seconds"] = round(
            time.perf_counter() - training_start, 3
        )
        write_json_atomic(history, history_path)
        LOGGER.info(
            "Epoch %d/%d: train_loss=%.6f validation_accuracy=%.4f "
            "validation_macro_f1=%.4f result_comparison_f1=%.4f",
            epoch_index + 1,
            training["epochs"],
            train_loss,
            validation_metrics["accuracy"],
            validation_metrics["macro_f1"],
            validation_metrics["per_class"]["Result comparison"]["f1"],
        )

    if best_epoch is None:
        raise RuntimeError("Training finished without selecting a validation checkpoint.")

    total_training_seconds = time.perf_counter() - training_start
    history["total_training_seconds"] = round(total_training_seconds, 3)
    history["best_epoch"] = best_epoch
    history["best_validation_macro_f1"] = round(
        best_validation_macro_f1,
        6,
    )
    write_json_atomic(history, history_path)

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    best_model = AutoModelForSequenceClassification.from_pretrained(
        checkpoint_dir,
        local_files_only=True,
    ).to(device)

    test_loader = _create_data_loader(
        dataset["test"],
        batch_size=training["evaluation_batch_size"],
        shuffle=False,
        seed=seed,
        num_workers=training["num_workers"],
        device=device,
    )
    test_metrics = evaluate_model(
        best_model,
        test_loader,
        device,
        id_to_label,
        use_fp16,
    )
    test_metrics.pop("_macro_f1_unrounded")
    metrics = {
        "selection_metric": "validation macro-F1",
        "best_epoch": best_epoch,
        "best_validation_macro_f1": round(best_validation_macro_f1, 6),
        "test_metrics": test_metrics,
        "test_evaluated_after_best_checkpoint_reload": True,
        "checkpoint_path": str(checkpoint_dir),
        "training_duration_seconds": round(total_training_seconds, 3),
        "runtime": runtime,
        "source_data_limitations": teacher_config["source_data_limitations"],
        "class_weighting": False,
        "oversampling": False,
    }
    write_json_atomic(metrics, metrics_path)
    LOGGER.info(
        "Test results from reloaded best checkpoint: accuracy=%.4f "
        "macro_precision=%.4f macro_recall=%.4f macro_f1=%.4f",
        test_metrics["accuracy"],
        test_metrics["macro_precision"],
        test_metrics["macro_recall"],
        test_metrics["macro_f1"],
    )
    LOGGER.info("Training history: %s", history_path)
    LOGGER.info("Evaluation metrics: %s", metrics_path)
    LOGGER.info("Best model and tokenizer: %s", checkpoint_dir)
    return metrics
