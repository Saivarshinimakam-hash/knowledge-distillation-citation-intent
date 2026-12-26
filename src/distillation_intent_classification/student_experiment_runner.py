"""Experiment-matrix handling and runtime setup for student training."""

from __future__ import annotations

from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import torch
from datasets import DatasetDict, load_from_disk
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .student_model import STUDENT_LAYER_MAPPINGS, build_student_model
from .student_training import TRAINING_METHODS, run_training_experiment
from .teacher_trainer import validate_processed_dataset


def read_experiment_config(path: Path) -> dict[str, Any]:
    try:
        config = json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid experiment configuration: {path}") from error
    if not isinstance(config, dict):
        raise ValueError(f"Expected a JSON object in {path}.")
    return config


def make_experiment_id(student: str, method: str) -> str:
    if student not in STUDENT_LAYER_MAPPINGS or method not in TRAINING_METHODS:
        raise ValueError(f"Unsupported experiment: {student} / {method}.")
    method_slug = method.lower().replace(" ", "-")
    return f"{student.lower()}-{method_slug}"


def configured_experiments(config: dict[str, Any]) -> list[dict[str, str]]:
    experiments = []
    seen: set[str] = set()
    for item in config.get("experiments", []):
        student = item.get("student")
        method = item.get("method")
        experiment_id = make_experiment_id(student, method)
        if experiment_id in seen:
            raise ValueError(f"Duplicate student experiment ID: {experiment_id}.")
        seen.add(experiment_id)
        experiments.append(
            {
                "experiment_id": experiment_id,
                "student": student,
                "method": method,
            }
        )
    expected = len(STUDENT_LAYER_MAPPINGS) * len(TRAINING_METHODS)
    if len(experiments) != expected or seen != {
        make_experiment_id(student, method)
        for student in STUDENT_LAYER_MAPPINGS
        for method in TRAINING_METHODS
    }:
        raise ValueError(f"Experiment matrix must contain exactly {expected} unique runs.")
    return experiments


def _finite_metric(value: Any) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(float(value))


def is_valid_completed_result(
    result_path: Path,
    experiment_id: str,
) -> bool:
    """Return true only for complete, metric-bearing results with a saved model."""
    try:
        result = json.loads(Path(result_path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if not isinstance(result, dict):
        return False
    training_config = result.get("training_config")
    if not isinstance(training_config, dict):
        return False
    configured_epochs = training_config.get("epochs")
    if (
        result.get("status") != "completed"
        or result.get("experiment_id") != experiment_id
        or not isinstance(result.get("seed"), int)
        or not isinstance(result.get("best_epoch"), int)
        or result["best_epoch"] <= 0
        or not isinstance(result.get("parameter_count"), int)
        or result["parameter_count"] <= 0
        or not isinstance(result.get("checkpoint_size_bytes"), int)
        or result["checkpoint_size_bytes"] <= 0
        or not _finite_metric(result.get("training_duration_seconds"))
        or float(result["training_duration_seconds"]) < 0
        or not isinstance(configured_epochs, int)
        or result["best_epoch"] > configured_epochs
    ):
        return False
    metrics_required = (
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "per_class",
        "confusion_matrix",
        "confusion_matrix_labels",
    )
    for key in ("validation_metrics", "test_metrics"):
        metrics = result.get(key)
        if not isinstance(metrics, dict) or any(
            not _finite_metric(metrics.get(metric))
            for metric in metrics_required[:4]
        ):
            return False
        if not isinstance(metrics.get("per_class"), dict) or not isinstance(
            metrics.get("confusion_matrix"), list
        ):
            return False
        per_class = metrics["per_class"]
        if len(per_class) != 3 or any(
            not isinstance(class_metrics, dict)
            or any(
                not _finite_metric(class_metrics.get(metric))
                for metric in ("precision", "recall", "f1")
            )
            for class_metrics in per_class.values()
        ):
            return False
        confusion_matrix = metrics["confusion_matrix"]
        if (
            len(confusion_matrix) != 3
            or not isinstance(metrics.get("confusion_matrix_labels"), list)
            or len(metrics["confusion_matrix_labels"]) != 3
            or any(
                not isinstance(row, list)
                or len(row) != 3
                or any(not isinstance(value, int) or value < 0 for value in row)
                for row in confusion_matrix
            )
        ):
            return False
    checkpoint_value = result.get("checkpoint")
    if not isinstance(checkpoint_value, str) or not checkpoint_value:
        return False
    checkpoint = Path(result_path).parent / checkpoint_value
    return (
        checkpoint.is_dir()
        and (checkpoint / "config.json").is_file()
        and (checkpoint / "tokenizer_config.json").is_file()
        and any(
            (checkpoint / filename).is_file()
            for filename in ("model.safetensors", "pytorch_model.bin")
        )
    )


def archive_experiment_output(output_dir: Path) -> Path | None:
    """Preserve prior run artifacts before an explicit rerun."""
    if not output_dir.exists():
        return None
    timestamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    archive = output_dir.with_name(f"{output_dir.name}-rerun-{timestamp}")
    suffix = 1
    while archive.exists():
        archive = output_dir.with_name(f"{output_dir.name}-rerun-{timestamp}-{suffix}")
        suffix += 1
    output_dir.replace(archive)
    return archive


def resolve_device(device_name: str) -> torch.device:
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    if device_name == "cpu":
        return torch.device("cpu")
    if device_name == "cuda" or (device_name == "auto" and torch.cuda.is_available()):
        return torch.device("cuda")
    if device_name != "auto":
        raise ValueError("device must be auto, cpu or cuda.")
    return torch.device("cpu")


def resolve_project_path(value: str | Path, project_root: Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else project_root / path


def checkpoint_fingerprint(checkpoint_dir: Path) -> str:
    """Match the cache generator's SHA-256 fingerprint for a local teacher."""
    weight_files = sorted(checkpoint_dir.glob("*.safetensors"))
    weight_files.extend(sorted(checkpoint_dir.glob("pytorch_model*.bin")))
    if not weight_files:
        raise FileNotFoundError(
            f"No PyTorch or safetensors weights found in {checkpoint_dir}."
        )
    digest = hashlib.sha256()
    for path in weight_files:
        digest.update(path.name.encode("utf-8"))
        with path.open("rb") as source:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(block)
    return digest.hexdigest()


def load_experiment_runtime(
    config: dict[str, Any],
    project_root: Path,
    *,
    teacher_checkpoint: Path | None = None,
) -> dict[str, Any]:
    """Load verified processed splits and the local fixed teacher, with no training."""
    data_config_path = resolve_project_path(config["data_config_path"], project_root)
    teacher_config_path = resolve_project_path(config["teacher_config_path"], project_root)
    cache_config_path = resolve_project_path(
        config["teacher_cache_config_path"], project_root
    )
    data_config = read_experiment_config(data_config_path)
    teacher_config = read_experiment_config(teacher_config_path)
    cache_config = read_experiment_config(cache_config_path)

    dataset_dir = resolve_project_path(config["processed_dataset_dir"], project_root)
    manifest_path = dataset_dir / "_preparation_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Processed dataset manifest not found: {manifest_path}")
    manifest = read_experiment_config(manifest_path)
    if manifest.get("seed") != config["seed"] or manifest.get(
        "max_sequence_length"
    ) != data_config["max_sequence_length"]:
        raise ValueError("Processed dataset manifest does not match experiment config.")
    dataset = load_from_disk(str(dataset_dir))
    if not isinstance(dataset, DatasetDict):
        raise TypeError(f"Expected a DatasetDict at {dataset_dir}.")
    validate_processed_dataset(dataset, data_config, teacher_config)

    checkpoint = teacher_checkpoint
    if checkpoint is None and config.get("teacher_checkpoint"):
        checkpoint = resolve_project_path(config["teacher_checkpoint"], project_root)
    if checkpoint is None:
        default = resolve_project_path(
            teacher_config["outputs"]["artifact_dir"], project_root
        )
        candidates = (default / "best_model", default)
        checkpoint = next((path for path in candidates if path.is_dir()), default)
    if not checkpoint.is_dir():
        raise FileNotFoundError(
            "A local fine-tuned teacher checkpoint is required; provide "
            f"--teacher-checkpoint. Checked: {checkpoint}"
        )
    teacher = AutoModelForSequenceClassification.from_pretrained(
        str(checkpoint),
        local_files_only=True,
    )
    if teacher.config.model_type != "bert" or teacher.config.num_labels != 3:
        raise ValueError("Teacher checkpoint must be a three-class BERT classifier.")
    expected_layers = {
        "S2": (0, 11),
        "S4": (0, 4, 7, 11),
        "S6": (0, 2, 4, 7, 9, 11),
    }
    if expected_layers != STUDENT_LAYER_MAPPINGS:
        raise RuntimeError("Student layer mappings differ from the documented design.")
    if cache_config.get("selected_teacher_layers") != [0, 2, 4, 7, 9, 11]:
        raise ValueError("Teacher-cache configuration changed the approved layer set.")
    tokenizer = AutoTokenizer.from_pretrained(
        data_config["tokenizer"]["repository"],
        revision=data_config["tokenizer"]["revision"],
    )

    return {
        "dataset": dataset,
        "teacher": teacher,
        "tokenizer": tokenizer,
        "teacher_checkpoint": checkpoint.resolve(),
        "teacher_checkpoint_sha256": checkpoint_fingerprint(checkpoint),
        "data_config": data_config,
        "teacher_config": teacher_config,
        "cache_config": cache_config,
    }


def run_one_experiment(
    experiment: dict[str, str],
    config: dict[str, Any],
    runtime: dict[str, Any],
    project_root: Path,
    *,
    training_overrides: dict[str, Any] | None = None,
    cache_dir: Path | None = None,
) -> dict[str, Any]:
    """Construct and train a student using a previously loaded fixed teacher."""
    student_config = dict(config["training"])
    if training_overrides:
        student_config.update(
            {key: value for key, value in training_overrides.items() if value is not None}
        )
    student_config["seed"] = int(config["seed"])
    student_config["teacher_checkpoint"] = str(runtime["teacher_checkpoint"])
    student_config["teacher_checkpoint_sha256"] = runtime[
        "teacher_checkpoint_sha256"
    ]
    student_config["teacher_model_repository"] = runtime["teacher_config"][
        "model_repository"
    ]
    student_config["teacher_model_revision"] = runtime["teacher_config"][
        "model_revision"
    ]

    output_root = resolve_project_path(config["output_dir"], project_root)
    output_dir = output_root / experiment["experiment_id"]
    device = resolve_device(config.get("device", "auto"))
    student_config["device"] = str(device)
    cache = cache_dir or resolve_project_path(config["teacher_cache_dir"], project_root)
    model = build_student_model(runtime["teacher"], experiment["student"])
    tokenizer = runtime["tokenizer"]
    class_names = [
        item["display_name"] for item in runtime["teacher_config"]["classes"]
    ]
    return run_training_experiment(
        model,
        runtime["dataset"]["train"],
        runtime["dataset"]["validation"],
        runtime["dataset"]["test"],
        experiment=experiment,
        training_config=student_config,
        output_dir=output_dir,
        device=device,
        cache_dir=cache if experiment["method"] != "CE" else None,
        tokenizer=tokenizer,
        label_column=runtime["data_config"]["label_column"],
        id_column=cache_config_id_column(runtime["cache_config"]),
        text_column=runtime["data_config"]["text_column"],
        expected_teacher_checkpoint_sha256=(
            runtime["teacher_checkpoint_sha256"]
            if experiment["method"] != "CE"
            else None
        ),
        expected_teacher_revision=(
            runtime["teacher_config"]["model_revision"]
            if experiment["method"] != "CE"
            else None
        ),
        class_names=class_names,
        resume=True,
    )


def cache_config_id_column(cache_config: dict[str, Any]) -> str:
    return str(cache_config.get("id_column", "id"))


def experiment_training_config(
    config: dict[str, Any],
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return validated settings for CLI display or execution."""
    training = dict(config["training"])
    if overrides:
        training.update({key: value for key, value in overrides.items() if value is not None})
    return training
