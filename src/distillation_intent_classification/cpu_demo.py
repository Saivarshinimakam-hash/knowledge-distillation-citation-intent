"""Lightweight, reproducible CPU knowledge-distillation demonstration."""

from __future__ import annotations

import csv
import hashlib
import json
import random
import re
import statistics
import time
import uuid
from pathlib import Path
from typing import Any, Sequence

import torch
from datasets import DatasetDict, load_from_disk
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from .student_evaluation import classification_metrics


CLASS_NAMES = ("Method", "Background", "Result comparison")
TOKEN_PATTERN = re.compile(r"(?u)\b[^\W_][\w'-]*\b")
CPU_DEMO_FORMAT_VERSION = 1


def seed_cpu_demo(seed: int) -> None:
    """Set deterministic CPU RNG state for a repeatable demonstration."""
    random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def _atomic_json(value: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _atomic_torch_save(value: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        torch.save(value, temporary)
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _atomic_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    fieldnames = list(rows[0]) if rows else []
    try:
        with temporary.open("w", newline="", encoding="utf-8") as destination:
            writer = csv.DictWriter(destination, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def hash_text(text: str, feature_count: int, use_bigrams: bool) -> list[int]:
    """Map text terms to stable feature IDs without a learned vocabulary."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Every citation sentence must be a non-empty string.")
    if feature_count <= 0:
        raise ValueError("feature_count must be positive.")
    tokens = TOKEN_PATTERN.findall(text.casefold())
    if not tokens:
        raise ValueError("Citation sentence contains no usable word tokens.")
    terms = [f"u:{token}" for token in tokens]
    if use_bigrams:
        terms.extend(
            f"b:{first}\u241f{second}"
            for first, second in zip(tokens, tokens[1:])
        )
    return [
        1
        + int.from_bytes(
            hashlib.blake2b(term.encode("utf-8"), digest_size=8).digest(),
            "little",
        )
        % feature_count
        for term in terms
    ]


class HashedBagClassifier(nn.Module):
    """Small embedding-bag classifier; the teacher has a wider feature space."""

    def __init__(
        self,
        feature_count: int,
        embedding_dim: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.embedding = nn.EmbeddingBag(
            feature_count + 1,
            embedding_dim,
            mode="mean",
            padding_idx=0,
            include_last_offset=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(embedding_dim, len(CLASS_NAMES))

    def forward(
        self,
        feature_ids: torch.Tensor,
        offsets: torch.Tensor,
    ) -> torch.Tensor:
        pooled = self.embedding(feature_ids, offsets)
        return self.classifier(self.dropout(pooled))


class EncodedTextDataset(Dataset):
    def __init__(
        self,
        encoded_texts: list[list[int]],
        labels: Sequence[int] | None = None,
    ) -> None:
        if not encoded_texts:
            raise ValueError("Cannot create a model dataset from zero examples.")
        if labels is not None and len(encoded_texts) != len(labels):
            raise ValueError("Encoded texts and labels must have equal lengths.")
        self.encoded_texts = encoded_texts
        self.labels = list(labels) if labels is not None else None

    def __len__(self) -> int:
        return len(self.encoded_texts)

    def __getitem__(self, index: int) -> tuple[int, list[int], int | None]:
        label = self.labels[index] if self.labels is not None else None
        return index, self.encoded_texts[index], label


def _collate_encoded(
    examples: list[tuple[int, list[int], int | None]],
) -> dict[str, torch.Tensor]:
    flattened: list[int] = []
    offsets = [0]
    indices = []
    labels = []
    for index, feature_ids, label in examples:
        if not feature_ids:
            raise ValueError("Encoded examples must contain at least one feature.")
        indices.append(index)
        flattened.extend(feature_ids)
        offsets.append(len(flattened))
        if label is not None:
            labels.append(label)
    batch = {
        "indices": torch.tensor(indices, dtype=torch.long),
        "feature_ids": torch.tensor(flattened, dtype=torch.long),
        "offsets": torch.tensor(offsets, dtype=torch.long),
    }
    if labels:
        batch["labels"] = torch.tensor(labels, dtype=torch.long)
    return batch


def _logits_for_texts(
    model: HashedBagClassifier,
    encoded_texts: list[list[int]],
    batch_size: int,
) -> torch.Tensor:
    loader = DataLoader(
        EncodedTextDataset(encoded_texts),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=_collate_encoded,
    )
    outputs = []
    model.eval()
    with torch.inference_mode():
        for batch in loader:
            outputs.append(model(batch["feature_ids"], batch["offsets"]))
    return torch.cat(outputs, dim=0)


def _metrics_from_logits(
    labels: Sequence[int],
    logits: torch.Tensor,
) -> dict[str, Any]:
    predictions = logits.argmax(dim=-1).tolist()
    metrics = classification_metrics(
        [int(label) for label in labels],
        [int(prediction) for prediction in predictions],
        list(CLASS_NAMES),
    )
    for class_id, class_name in enumerate(CLASS_NAMES):
        metrics["per_class"][class_name]["support"] = sum(
            int(label) == class_id for label in labels
        )
    return metrics


def _fit_model(
    model: HashedBagClassifier,
    train_dataset: EncodedTextDataset,
    validation_texts: list[list[int]],
    validation_labels: Sequence[int],
    *,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    seed: int,
    output_dir: Path,
    model_config: dict[str, Any],
    teacher_logits: torch.Tensor | None = None,
    temperature: float = 3.0,
    alpha: float = 0.7,
) -> tuple[list[dict[str, Any]], int, dict[str, Any]]:
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        collate_fn=_collate_encoded,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    best_macro_f1 = -1.0
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, Any]] = []
    started = time.perf_counter()
    checkpoint_path = output_dir / "model.pt"
    config_path = output_dir / "config.json"
    _atomic_json(model_config, config_path)

    if teacher_logits is not None and len(teacher_logits) != len(train_dataset):
        raise ValueError("Training teacher logits do not align with student examples.")
    if teacher_logits is not None and (
        not torch.isfinite(teacher_logits).all().item()
        or teacher_logits.shape != (len(train_dataset), len(CLASS_NAMES))
    ):
        raise ValueError("Training teacher logits have invalid shape or values.")

    for epoch_index in range(epochs):
        model.train()
        loss_total = 0.0
        example_total = 0
        for batch in loader:
            logits = model(batch["feature_ids"], batch["offsets"])
            labels = batch["labels"]
            hard_loss = F.cross_entropy(logits, labels)
            if teacher_logits is None:
                loss = hard_loss
            else:
                soft_loss = F.kl_div(
                    F.log_softmax(logits / temperature, dim=-1),
                    F.softmax(teacher_logits[batch["indices"]] / temperature, dim=-1),
                    reduction="batchmean",
                )
                loss = (1.0 - alpha) * hard_loss + (
                    alpha * temperature * temperature * soft_loss
                )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            batch_count = labels.shape[0]
            loss_total += float(loss.detach()) * batch_count
            example_total += batch_count

        validation_logits = _logits_for_texts(
            model,
            validation_texts,
            batch_size,
        )
        validation_metrics = _metrics_from_logits(validation_labels, validation_logits)
        epoch_metrics = {
            "epoch": epoch_index + 1,
            "training_loss": loss_total / example_total,
            "validation_metrics": validation_metrics,
            "selected_as_best": False,
        }
        if validation_metrics["macro_f1"] > best_macro_f1:
            best_macro_f1 = validation_metrics["macro_f1"]
            best_epoch = epoch_index + 1
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }
            epoch_metrics["selected_as_best"] = True
            _atomic_torch_save(best_state, checkpoint_path)
        history.append(epoch_metrics)
        _atomic_json(
            {
                "status": "in_progress",
                "best_epoch": best_epoch,
                "history": history,
            },
            output_dir / "history.json",
        )

    if best_state is None:
        raise RuntimeError("Training ended without a validation-selected checkpoint.")
    model.load_state_dict(best_state)
    model.eval()
    saved_config = dict(model_config)
    saved_config.update(
        {
            "best_epoch": best_epoch,
            "training_seconds": time.perf_counter() - started,
        }
    )
    _atomic_json(saved_config, config_path)
    return history, best_epoch, history[best_epoch - 1]["validation_metrics"]


def _checkpoint_bytes(model_dir: Path) -> int:
    return sum(path.stat().st_size for path in model_dir.rglob("*") if path.is_file())


def benchmark_cpu_inference(
    model: HashedBagClassifier,
    encoded_texts: list[list[int]],
    *,
    warmup_runs: int = 5,
    measured_runs: int = 50,
) -> dict[str, float]:
    if not encoded_texts:
        raise ValueError("Cannot benchmark inference without examples.")
    feature_ids = torch.tensor(encoded_texts[0], dtype=torch.long)
    offsets = torch.tensor([0, len(encoded_texts[0])], dtype=torch.long)
    model.eval()
    with torch.inference_mode():
        for _ in range(warmup_runs):
            model(feature_ids, offsets)
        durations = []
        for _ in range(measured_runs):
            start = time.perf_counter()
            model(feature_ids, offsets)
            durations.append(time.perf_counter() - start)
    durations.sort()
    median_seconds = statistics.median(durations)
    p95_seconds = durations[min(len(durations) - 1, int(0.95 * len(durations)))]
    return {
        "batch_size": 1,
        "warmup_runs": warmup_runs,
        "measured_runs": measured_runs,
        "median_latency_ms": median_seconds * 1000,
        "p95_latency_ms": p95_seconds * 1000,
        "throughput_examples_per_second": 1.0 / median_seconds,
    }


def _encode_split(
    split: Any,
    *,
    text_column: str,
    label_column: str,
    feature_count: int,
    use_bigrams: bool,
) -> tuple[list[list[int]], list[int]]:
    if text_column not in split.column_names or label_column not in split.column_names:
        raise ValueError(
            f"Split must contain {text_column!r} and {label_column!r} columns."
        )
    texts = split[text_column]
    labels = [int(value) for value in split[label_column]]
    if not texts:
        raise ValueError("SciCite split is empty.")
    if any(label not in range(len(CLASS_NAMES)) for label in labels):
        raise ValueError("SciCite labels must be the configured IDs 0, 1 and 2.")
    encoded = [
        hash_text(text, feature_count, use_bigrams)
        for text in texts
    ]
    return encoded, labels


def _evaluate_split(
    model: HashedBagClassifier,
    encoded_texts: list[list[int]],
    labels: Sequence[int],
    batch_size: int,
) -> dict[str, Any]:
    return _metrics_from_logits(
        labels,
        _logits_for_texts(model, encoded_texts, batch_size),
    )


def run_cpu_distillation_demo(
    dataset: DatasetDict,
    output_dir: Path,
    *,
    seed: int = 42,
    epochs: int = 3,
    batch_size: int = 128,
    temperature: float = 3.0,
    alpha: float = 0.7,
    learning_rate: float = 0.01,
    text_column: str = "string",
    label_column: str = "label",
) -> dict[str, Any]:
    """Fit a lightweight teacher and soft-label student using train data only."""
    if not isinstance(dataset, DatasetDict):
        raise TypeError("Expected a processed SciCite DatasetDict.")
    if list(dataset.keys()) != ["train", "validation", "test"]:
        raise ValueError("Dataset must contain train, validation and test splits.")
    if epochs <= 0 or batch_size <= 0 or learning_rate <= 0 or temperature <= 0:
        raise ValueError("epochs, batch_size, learning_rate and temperature must be positive.")
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be between zero and one.")

    output_dir = Path(output_dir)
    teacher_dir = output_dir / "teacher"
    student_dir = output_dir / "student"
    output_dir.mkdir(parents=True, exist_ok=True)
    seed_cpu_demo(seed)
    results_path = output_dir / "results.json"
    _atomic_json(
        {
            "status": "in_progress",
            "mode": "cpu_demo",
            "description": "Lightweight hashed-bag teacher/student demonstration; not SciBERT research.",
            "seed": seed,
        },
        results_path,
    )

    teacher_config = {
        "format_version": CPU_DEMO_FORMAT_VERSION,
        "mode": "cpu_demo",
        "role": "teacher",
        "feature_count": 16384,
        "embedding_dim": 64,
        "use_bigrams": True,
        "class_names": list(CLASS_NAMES),
        "seed": seed,
        "device": "cpu",
    }
    student_config = {
        "format_version": CPU_DEMO_FORMAT_VERSION,
        "mode": "cpu_demo",
        "role": "student",
        "feature_count": 4096,
        "embedding_dim": 24,
        "use_bigrams": False,
        "class_names": list(CLASS_NAMES),
        "seed": seed + 1,
        "device": "cpu",
        "training_method": "soft_kd",
        "temperature": temperature,
        "alpha": alpha,
    }

    teacher_train, train_labels = _encode_split(
        dataset["train"],
        text_column=text_column,
        label_column=label_column,
        feature_count=teacher_config["feature_count"],
        use_bigrams=teacher_config["use_bigrams"],
    )
    teacher_validation, validation_labels = _encode_split(
        dataset["validation"],
        text_column=text_column,
        label_column=label_column,
        feature_count=teacher_config["feature_count"],
        use_bigrams=teacher_config["use_bigrams"],
    )
    teacher = HashedBagClassifier(
        teacher_config["feature_count"],
        teacher_config["embedding_dim"],
    )
    teacher_history, teacher_best_epoch, _ = _fit_model(
        teacher,
        EncodedTextDataset(teacher_train, train_labels),
        teacher_validation,
        validation_labels,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        seed=seed,
        output_dir=teacher_dir,
        model_config=teacher_config,
    )

    with torch.inference_mode():
        train_teacher_logits = _logits_for_texts(
            teacher,
            teacher_train,
            batch_size,
        ).detach().cpu()
    if train_teacher_logits.shape != (len(train_labels), len(CLASS_NAMES)):
        raise RuntimeError("Generated teacher logits do not align with training examples.")
    _atomic_torch_save(
        {
            "source_split": "train",
            "example_count": len(train_labels),
            "logits": train_teacher_logits,
        },
        output_dir / "teacher_train_logits.pt",
    )

    seed_cpu_demo(seed + 1)
    student_train, student_train_labels = _encode_split(
        dataset["train"],
        text_column=text_column,
        label_column=label_column,
        feature_count=student_config["feature_count"],
        use_bigrams=student_config["use_bigrams"],
    )
    student_validation, student_validation_labels = _encode_split(
        dataset["validation"],
        text_column=text_column,
        label_column=label_column,
        feature_count=student_config["feature_count"],
        use_bigrams=student_config["use_bigrams"],
    )
    if student_train_labels != train_labels or student_validation_labels != validation_labels:
        raise RuntimeError("Teacher and student labels do not match by split row.")
    student = HashedBagClassifier(
        student_config["feature_count"],
        student_config["embedding_dim"],
    )
    student_history, student_best_epoch, _ = _fit_model(
        student,
        EncodedTextDataset(student_train, student_train_labels),
        student_validation,
        student_validation_labels,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        seed=seed + 1,
        output_dir=student_dir,
        model_config=student_config,
        teacher_logits=train_teacher_logits,
        temperature=temperature,
        alpha=alpha,
    )

    teacher_test, test_labels = _encode_split(
        dataset["test"],
        text_column=text_column,
        label_column=label_column,
        feature_count=teacher_config["feature_count"],
        use_bigrams=teacher_config["use_bigrams"],
    )
    student_test, student_test_labels = _encode_split(
        dataset["test"],
        text_column=text_column,
        label_column=label_column,
        feature_count=student_config["feature_count"],
        use_bigrams=student_config["use_bigrams"],
    )
    if student_test_labels != test_labels:
        raise RuntimeError("Teacher and student test labels do not match by split row.")
    teacher_val_metrics = _evaluate_split(
        teacher, teacher_validation, validation_labels, batch_size
    )
    teacher_test_metrics = _evaluate_split(teacher, teacher_test, test_labels, batch_size)
    student_val_metrics = _evaluate_split(
        student, student_validation, validation_labels, batch_size
    )
    student_test_metrics = _evaluate_split(student, student_test, test_labels, batch_size)
    teacher_latency = benchmark_cpu_inference(teacher, teacher_test)
    student_latency = benchmark_cpu_inference(student, student_test)

    for model_dir, config in (
        (teacher_dir, teacher_config),
        (student_dir, student_config),
    ):
        config_path = model_dir / "config.json"
        saved_config = json.loads(config_path.read_text(encoding="utf-8"))
        saved_config["parameter_count"] = sum(
            parameter.numel()
            for parameter in (teacher if model_dir == teacher_dir else student).parameters()
        )
        _atomic_json(saved_config, config_path)

    training_history = {
        "status": "completed",
        "mode": "cpu_demo",
        "seed": seed,
        "teacher": {
            "best_epoch": teacher_best_epoch,
            "epochs": teacher_history,
        },
        "student": {
            "best_epoch": student_best_epoch,
            "epochs": student_history,
        },
    }
    _atomic_json(training_history, output_dir / "history.json")

    teacher_parameters = sum(parameter.numel() for parameter in teacher.parameters())
    student_parameters = sum(parameter.numel() for parameter in student.parameters())
    teacher_size = _checkpoint_bytes(teacher_dir)
    student_size = _checkpoint_bytes(student_dir)
    result = {
        "status": "completed",
        "mode": "cpu_demo",
        "title": "Lightweight CPU knowledge-distillation demonstration",
        "is_scibert_research": False,
        "seed": seed,
        "device": "cpu",
        "training_config": {
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "temperature": temperature,
            "alpha": alpha,
            "student_objective": "(1-alpha)*CE + alpha*T^2*KL",
        },
        "training_duration_seconds": {
            "teacher": json.loads(
                (teacher_dir / "config.json").read_text(encoding="utf-8")
            )["training_seconds"],
            "student": json.loads(
                (student_dir / "config.json").read_text(encoding="utf-8")
            )["training_seconds"],
        },
        "split_sizes": {name: len(split) for name, split in dataset.items()},
        "teacher": {
            "architecture": "hashed unigram+bigram EmbeddingBag, 64 dimensions",
            "best_epoch": teacher_best_epoch,
            "parameter_count": teacher_parameters,
            "checkpoint_size_bytes": teacher_size,
            "validation_metrics": teacher_val_metrics,
            "test_metrics": teacher_test_metrics,
            "cpu_inference": teacher_latency,
            "checkpoint": "teacher/model.pt",
        },
        "student": {
            "architecture": "hashed unigram EmbeddingBag, 24 dimensions",
            "training_method": "soft_kd",
            "best_epoch": student_best_epoch,
            "parameter_count": student_parameters,
            "checkpoint_size_bytes": student_size,
            "validation_metrics": student_val_metrics,
            "test_metrics": student_test_metrics,
            "cpu_inference": student_latency,
            "checkpoint": "student/model.pt",
        },
        "teacher_targets": {
            "source_split": "train",
            "example_count": len(train_labels),
            "path": "teacher_train_logits.pt",
        },
        "limitations": [
            "This lightweight demonstration is not the SciBERT teacher or S2/S4/S6 research experiment.",
            "Teacher targets are generated only for training rows; validation selects checkpoints and test is used only for final evaluation.",
            "Hash-based features are used to keep the CPU workflow small and fast.",
        ],
    }
    _atomic_json(result, results_path)

    csv_rows = []
    for model_name, model_result in (("CPU demo teacher", result["teacher"]), ("CPU demo student", result["student"])):
        for split_name in ("validation", "test"):
            metrics = model_result[f"{split_name}_metrics"]
            csv_rows.append(
                {
                    "mode": "cpu_demo",
                    "model": model_name,
                    "split": split_name,
                    "accuracy": metrics["accuracy"],
                    "macro_precision": metrics["macro_precision"],
                    "macro_recall": metrics["macro_recall"],
                    "macro_f1": metrics["macro_f1"],
                    "parameter_count": model_result["parameter_count"],
                    "checkpoint_size_bytes": model_result["checkpoint_size_bytes"],
                    "cpu_median_latency_ms": model_result["cpu_inference"]["median_latency_ms"],
                    "cpu_p95_latency_ms": model_result["cpu_inference"]["p95_latency_ms"],
                    "throughput_examples_per_second": model_result["cpu_inference"]["throughput_examples_per_second"],
                }
            )
    _atomic_csv(csv_rows, output_dir / "metrics.csv")
    return result


def load_cpu_demo_checkpoint(
    checkpoint_path: Path,
    *,
    expected_role: str | None = "student",
) -> tuple[HashedBagClassifier, dict[str, Any]]:
    """Reload a saved local CPU demo checkpoint and validate its format."""
    checkpoint_path = Path(checkpoint_path)
    config_path = checkpoint_path.parent / "config.json"
    if not checkpoint_path.is_file() or not config_path.is_file():
        raise FileNotFoundError(
            f"CPU demo checkpoint requires model.pt and config.json: {checkpoint_path.parent}"
        )
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("format_version") != CPU_DEMO_FORMAT_VERSION or config.get("mode") != "cpu_demo":
        raise ValueError("Checkpoint is not a supported CPU demo model.")
    role = config.get("role")
    if (
        role not in {"teacher", "student"}
        or (expected_role is not None and role != expected_role)
        or config.get("class_names") != list(CLASS_NAMES)
    ):
        raise ValueError("CPU demo checkpoint has an unexpected role or label mapping.")
    model = HashedBagClassifier(
        int(config["feature_count"]),
        int(config["embedding_dim"]),
    )
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model, config


def predict_cpu_demo(
    model: HashedBagClassifier,
    config: dict[str, Any],
    text: str,
) -> dict[str, Any]:
    role = config.get("role")
    if role not in {"teacher", "student"}:
        raise ValueError("CPU demo model configuration has an unsupported role.")
    features = hash_text(
        text,
        int(config["feature_count"]),
        bool(config["use_bigrams"]),
    )
    logits = _logits_for_texts(model, [features], batch_size=1)[0]
    probabilities = torch.softmax(logits, dim=-1).tolist()
    predicted_id = max(range(len(probabilities)), key=probabilities.__getitem__)
    return {
        "predicted_label": CLASS_NAMES[predicted_id],
        "predicted_id": predicted_id,
        "probabilities": {
            name: probabilities[index]
            for index, name in enumerate(CLASS_NAMES)
        },
        "model": f"CPU demonstration {role}",
    }


def load_processed_scicite(dataset_dir: Path) -> DatasetDict:
    """Load cached processed SciCite data or explain how to create it."""
    dataset_dir = Path(dataset_dir)
    if not dataset_dir.is_dir():
        raise FileNotFoundError(
            f"Processed SciCite data not found at {dataset_dir}. "
            "Download and tokenize the free dataset with: "
            "python scripts/inspect_scicite.py"
        )
    dataset = load_from_disk(str(dataset_dir))
    if not isinstance(dataset, DatasetDict):
        raise TypeError(f"Expected a saved SciCite DatasetDict at {dataset_dir}.")
    return dataset
