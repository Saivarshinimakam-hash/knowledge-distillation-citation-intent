"""Reusable student fine-tuning, distillation, checkpointing and resume logic."""

from __future__ import annotations

import json
import random
import shutil
import time
import uuid
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as functional
from torch.utils.data import DataLoader, RandomSampler

from .student_experiment_data import (
    CachedTrainingDataset,
    ExpandedCachedDataset,
    ShardBatchSampler,
    TokenizedSplitDataset,
    prepare_whitespace_augmentation,
)
from .student_model import STUDENT_LAYER_MAPPINGS, count_parameters
from .student_evaluation import evaluate_model
from .teacher_output_cache import TEACHER_HIDDEN_LAYERS


TRAINING_METHODS = ("CE", "Soft KD", "Feature KD", "Augmentation KD")
_INPUT_FIELDS = ("input_ids", "attention_mask", "token_type_ids")


def seed_everything(seed: int) -> None:
    """Seed Python and PyTorch CPU/CUDA generators for repeatable runs."""
    random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def compute_training_loss(
    logits: torch.Tensor,
    batch: dict[str, torch.Tensor],
    method: str,
    *,
    temperature: float = 3.0,
    kd_alpha: float = 0.7,
    feature_beta: float = 0.5,
    student_hidden_states: tuple[torch.Tensor, ...] | None = None,
    student_layer_mapping: tuple[int, ...] | None = None,
    teacher_feature_slots: dict[int, int] | None = None,
) -> torch.Tensor:
    """Compute one of the four documented objectives from train-only targets."""
    labels = batch["labels"]
    cross_entropy = functional.cross_entropy(logits.float(), labels)
    if method == "CE":
        return cross_entropy
    if method in ("Soft KD", "Augmentation KD"):
        if "teacher_logits" not in batch:
            raise ValueError(f"{method} requires cached training teacher logits.")
        if temperature <= 0 or not 0.0 <= kd_alpha <= 1.0:
            raise ValueError("Temperature must be positive and KD alpha in [0, 1].")
        teacher_logits = batch["teacher_logits"].float()
        distillation = functional.kl_div(
            functional.log_softmax(logits.float() / temperature, dim=-1),
            functional.softmax(teacher_logits / temperature, dim=-1),
            reduction="batchmean",
        )
        return (1.0 - kd_alpha) * cross_entropy + (
            kd_alpha * temperature * temperature * distillation
        )
    if method == "Feature KD":
        if (
            student_hidden_states is None
            or student_layer_mapping is None
            or teacher_feature_slots is None
            or "teacher_hidden_states" not in batch
        ):
            raise ValueError("Feature KD requires matched cached hidden states.")
        if not 0.0 <= feature_beta:
            raise ValueError("Feature KD beta must be non-negative.")
        mask = batch["attention_mask"].to(
            device=logits.device, dtype=torch.float32
        ).unsqueeze(-1)
        valid_elements = mask.sum() * logits.new_tensor(
            student_hidden_states[1].shape[-1], dtype=torch.float32
        )
        if valid_elements.item() <= 0:
            raise ValueError("Feature KD batch contains no unmasked token positions.")
        teacher_hidden = batch["teacher_hidden_states"].to(
            device=logits.device, dtype=torch.float32
        )
        layer_losses = []
        for student_index, teacher_layer in enumerate(student_layer_mapping, start=1):
            slot = teacher_feature_slots[teacher_layer]
            difference = (
                student_hidden_states[student_index].float() - teacher_hidden[:, slot]
            )
            layer_losses.append((difference.square() * mask).sum() / valid_elements)
        feature_loss = torch.stack(layer_losses).mean()
        return cross_entropy + feature_beta * feature_loss
    raise ValueError(f"Unknown student training method: {method!r}.")


def _atomic_json(value: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    temporary_path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary_path.replace(path)


def _atomic_torch_save(value: dict[str, Any], path: Path) -> None:
    temporary_path = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        torch.save(value, temporary_path)
        temporary_path.replace(path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def _load_checkpoint(path: Path) -> dict[str, Any]:
    value = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(value, dict):
        raise TypeError(f"Training checkpoint is not a mapping: {path}")
    return value


def _linear_warmup_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_ratio: float,
) -> torch.optim.lr_scheduler.LambdaLR:
    if total_steps <= 0 or not 0.0 <= warmup_ratio < 1.0:
        raise ValueError("Training steps must be positive and warmup ratio in [0, 1).")
    warmup_steps = int(total_steps * warmup_ratio)

    def scale(step: int) -> float:
        if warmup_steps and step < warmup_steps:
            return step / max(1, warmup_steps)
        return max(0.0, (total_steps - step) / max(1, total_steps - warmup_steps))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, scale)


def _save_pretrained_atomically(
    model: torch.nn.Module,
    destination: Path,
    tokenizer: Any | None,
) -> None:
    temporary_path = destination.with_name(
        f"{destination.name}.tmp-{uuid.uuid4().hex}"
    )
    previous_path = None
    try:
        model.save_pretrained(temporary_path, safe_serialization=True)
        if tokenizer is not None:
            tokenizer.save_pretrained(temporary_path)
        if destination.exists():
            previous_path = destination.with_name(
                f"{destination.name}.previous-{uuid.uuid4().hex}"
            )
            destination.replace(previous_path)
        try:
            temporary_path.replace(destination)
        except Exception:
            if previous_path and previous_path.exists() and not destination.exists():
                previous_path.replace(destination)
            raise
    finally:
        if temporary_path.exists():
            shutil.rmtree(temporary_path)


def _checkpoint_size(path: Path) -> int:
    return sum(file.stat().st_size for file in path.rglob("*") if file.is_file())


def run_training_experiment(
    model: torch.nn.Module,
    train_split: Any,
    validation_split: Any,
    test_split: Any,
    *,
    experiment: dict[str, str],
    training_config: dict[str, Any],
    output_dir: Path,
    device: torch.device,
    cache_dir: Path | None = None,
    tokenizer: Any | None = None,
    label_column: str = "label",
    id_column: str = "id",
    text_column: str = "string",
    expected_teacher_checkpoint_sha256: str | None = None,
    expected_teacher_revision: str | None = None,
    class_names: list[str] | None = None,
    resume: bool = True,
) -> dict[str, Any]:
    """Train one experiment, select by validation Macro-F1, then evaluate test once."""
    student_name = experiment["student"]
    method = experiment["method"]
    if student_name not in STUDENT_LAYER_MAPPINGS:
        raise ValueError(f"Unknown student {student_name!r}.")
    if method not in TRAINING_METHODS:
        raise ValueError(f"Unknown training method {method!r}.")

    required = (
        "seed",
        "epochs",
        "batch_size",
        "evaluation_batch_size",
        "learning_rate",
        "weight_decay",
        "gradient_accumulation_steps",
        "warmup_ratio",
        "max_gradient_norm",
        "temperature",
        "kd_alpha",
        "feature_beta",
        "augmentation_probability",
        "mixed_precision",
    )
    missing = [key for key in required if key not in training_config]
    if missing:
        raise ValueError(f"Missing training settings: {missing}.")
    if min(
        int(training_config["epochs"]),
        int(training_config["batch_size"]),
        int(training_config["evaluation_batch_size"]),
        int(training_config["gradient_accumulation_steps"]),
    ) <= 0:
        raise ValueError("Epoch, batch and accumulation sizes must be positive.")
    if cache_dir is None and method != "CE":
        raise ValueError(f"{method} requires the precomputed train teacher cache.")
    if method == "Augmentation KD" and tokenizer is None:
        raise ValueError("Augmentation KD requires the configured tokenizer.")

    use_amp = (
        bool(training_config["mixed_precision"])
        and device.type == "cuda"
        and torch.cuda.get_device_capability(device) >= (5, 3)
    )
    training_config = dict(training_config)
    training_config["device"] = str(device)
    training_config["mixed_precision_enabled"] = use_amp
    seed = int(training_config["seed"])
    seed_everything(seed)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    run_config = {
        "experiment": experiment,
        "training": training_config,
        "student_layer_mapping": list(STUDENT_LAYER_MAPPINGS[student_name]),
        "teacher_feature_layers": list(TEACHER_HIDDEN_LAYERS),
        "training_cache": str(cache_dir.resolve()) if cache_dir else None,
        "seed": seed,
    }
    config_path = output_dir / "experiment_config.json"
    if config_path.is_file():
        existing_config = json.loads(config_path.read_text(encoding="utf-8"))
        if existing_config != run_config:
            raise ValueError(
                "Existing experiment configuration differs; use --rerun or a new output."
            )
    else:
        _atomic_json(run_config, config_path)

    needs_cache = method != "CE"
    cached_train = (
        CachedTrainingDataset(
            train_split,
            Path(cache_dir),
            id_column=id_column,
            label_column=label_column,
            include_features=method == "Feature KD",
            expected_teacher_checkpoint_sha256=expected_teacher_checkpoint_sha256,
            expected_teacher_revision=expected_teacher_revision,
        )
        if needs_cache and cache_dir is not None
        else None
    )
    if method == "Augmentation KD":
        augmentation_records = prepare_whitespace_augmentation(
            train_split,
            tokenizer,
            probability=float(training_config["augmentation_probability"]),
            seed=seed,
            max_length=int(cached_train.manifest["metadata"]["max_sequence_length"]),
            text_column=text_column,
            id_column=id_column,
        )
    else:
        augmentation_records = []

    if cached_train is not None:
        active_train = cached_train
        sampler_groups = None
        if method == "Augmentation KD":
            selected_ids = {
                record["example_id"] for record in augmentation_records
            }
            source_ids = list(train_split[id_column])
            selected_indices = {
                index
                for index, example_id in enumerate(source_ids)
                if example_id in selected_ids
            }
            expanded_indices: list[int] = []
            sampler_groups = [[] for _ in cached_train.records]
            for source_index in range(len(cached_train)):
                shard_index = source_index // cached_train.shard_size
                sampler_groups[shard_index].append(len(expanded_indices))
                expanded_indices.append(source_index)
                if source_index in selected_indices:
                    sampler_groups[shard_index].append(len(expanded_indices))
                    expanded_indices.append(source_index)
            active_train = ExpandedCachedDataset(cached_train, expanded_indices)
        batch_sampler = ShardBatchSampler(
            len(active_train),
            int(cached_train.shard_size),
            int(training_config["batch_size"]),
            seed,
            groups=sampler_groups,
        )
        train_loader = DataLoader(active_train, batch_sampler=batch_sampler)
    else:
        generator = torch.Generator().manual_seed(seed)
        active_train = TokenizedSplitDataset(train_split, label_column)
        train_loader = DataLoader(
            active_train,
            batch_size=int(training_config["batch_size"]),
            sampler=RandomSampler(
                active_train,
                generator=generator,
            ),
        )
        batch_sampler = None
    validation_loader = DataLoader(
        TokenizedSplitDataset(validation_split, label_column),
        batch_size=int(training_config["evaluation_batch_size"]),
        shuffle=False,
    )
    test_loader = DataLoader(
        TokenizedSplitDataset(test_split, label_column),
        batch_size=int(training_config["evaluation_batch_size"]),
        shuffle=False,
    )

    model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training_config["learning_rate"]),
        weight_decay=float(training_config["weight_decay"]),
    )
    accumulation = int(training_config["gradient_accumulation_steps"])
    updates_per_epoch = (len(train_loader) + accumulation - 1) // accumulation
    scheduler = _linear_warmup_scheduler(
        optimizer,
        updates_per_epoch * int(training_config["epochs"]),
        float(training_config["warmup_ratio"]),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    last_checkpoint_path = output_dir / "last_checkpoint.pt"
    history_path = output_dir / "history.json"
    history: list[dict[str, Any]] = []
    start_epoch = 0
    best_macro_f1 = -1.0
    best_epoch = 0
    best_state_path: str | None = None
    elapsed_before_resume = 0.0

    if resume and last_checkpoint_path.is_file():
        checkpoint = _load_checkpoint(last_checkpoint_path)
        if checkpoint.get("run_config") != run_config:
            raise ValueError("Saved resumable checkpoint uses a different configuration.")
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        scheduler.load_state_dict(checkpoint["scheduler_state"])
        scaler.load_state_dict(checkpoint["scaler_state"])
        history = checkpoint["history"]
        start_epoch = int(checkpoint["completed_epoch"])
        best_macro_f1 = float(checkpoint["best_macro_f1"])
        best_epoch = int(checkpoint["best_epoch"])
        best_state_path = checkpoint["best_state_path"]
        elapsed_before_resume = float(checkpoint["elapsed_seconds"])
        random.setstate(checkpoint["python_rng_state"])
        torch.set_rng_state(checkpoint["torch_rng_state"])
        if torch.cuda.is_available() and checkpoint.get("cuda_rng_state") is not None:
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng_state"])

    started_at = time.monotonic()
    total_epochs = int(training_config["epochs"])
    for epoch_index in range(start_epoch, total_epochs):
        if batch_sampler is not None:
            batch_sampler.set_epoch(epoch_index)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        epoch_loss = 0.0
        accumulated_examples = 0
        for batch_index, batch in enumerate(train_loader):
            model_inputs = {
                key: value.to(device)
                for key, value in batch.items()
                if key in _INPUT_FIELDS
            }
            labels_batch = {key: value.to(device) for key, value in batch.items()}
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=use_amp,
            ):
                output = model(
                    **model_inputs,
                    output_hidden_states=method == "Feature KD",
                )
                loss = compute_training_loss(
                    output.logits,
                    labels_batch,
                    method,
                    temperature=float(training_config["temperature"]),
                    kd_alpha=float(training_config["kd_alpha"]),
                    feature_beta=float(training_config["feature_beta"]),
                    student_hidden_states=output.hidden_states,
                    student_layer_mapping=STUDENT_LAYER_MAPPINGS[student_name],
                    teacher_feature_slots=(
                        {
                            layer: cached_train.teacher_feature_slot(layer)
                            for layer in STUDENT_LAYER_MAPPINGS[student_name]
                        }
                        if cached_train is not None
                        and method == "Feature KD"
                        else None
                    ),
                )
            epoch_loss += float(loss.detach().item())
            batch_examples = int(batch["labels"].shape[0])
            accumulated_examples += batch_examples
            scaler.scale(loss * batch_examples).backward()
            last_in_group = (
                (batch_index + 1) % accumulation == 0
                or batch_index + 1 == len(train_loader)
            )
            if last_in_group:
                scaler.unscale_(optimizer)
                for parameter in model.parameters():
                    if parameter.grad is not None:
                        parameter.grad.div_(accumulated_examples)
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    float(training_config["max_gradient_norm"]),
                )
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                accumulated_examples = 0

        validation_metrics = evaluate_model(
            model,
            validation_loader,
            device,
            class_names,
            mixed_precision=use_amp,
        )
        validation_macro_f1 = float(validation_metrics["macro_f1"])
        completed_epoch = epoch_index + 1
        current_state = {
            key: value.detach().cpu().clone()
            for key, value in model.state_dict().items()
        }
        improved = validation_macro_f1 > best_macro_f1
        if improved:
            best_macro_f1 = validation_macro_f1
            best_epoch = completed_epoch
            best_state_path = f"best-epoch-{completed_epoch:04d}.pt"
            _atomic_torch_save(
                {"epoch": completed_epoch, "model_state": current_state},
                output_dir / best_state_path,
            )

        history.append(
            {
                "epoch": completed_epoch,
                "training_loss": epoch_loss / len(train_loader),
                "validation_metrics": validation_metrics,
                "learning_rate": float(optimizer.param_groups[0]["lr"]),
            }
        )
        elapsed = elapsed_before_resume + time.monotonic() - started_at
        _atomic_json(
            {
                "status": "in_progress",
                "experiment": experiment,
                "seed": seed,
                "training_config": training_config,
                "history": history,
            },
            history_path,
        )
        checkpoint_state = {
            "run_config": run_config,
            "model_state": current_state,
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "scaler_state": scaler.state_dict(),
            "completed_epoch": completed_epoch,
            "best_macro_f1": best_macro_f1,
            "best_epoch": best_epoch,
            "best_state_path": best_state_path,
            "history": history,
            "elapsed_seconds": elapsed,
            "python_rng_state": random.getstate(),
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state": (
                torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
            ),
        }
        _atomic_torch_save(checkpoint_state, last_checkpoint_path)
        for old_best in output_dir.glob("best-epoch-*.pt"):
            if old_best.name != best_state_path:
                old_best.unlink()

    if best_state_path is None:
        raise RuntimeError("Training ended without selecting a validation checkpoint.")
    best_state = _load_checkpoint(output_dir / best_state_path)
    model.load_state_dict(best_state["model_state"])
    model.to(device)
    checkpoint_dir = output_dir / "checkpoint"
    _save_pretrained_atomically(model, checkpoint_dir, tokenizer)
    test_metrics = evaluate_model(
        model,
        test_loader,
        device,
        class_names,
        mixed_precision=use_amp,
    )
    best_validation_metrics = history[best_epoch - 1]["validation_metrics"]
    total_duration = elapsed_before_resume + time.monotonic() - started_at
    result = {
        "status": "completed",
        "experiment_id": experiment.get("experiment_id"),
        "student": student_name,
        "method": method,
        "seed": seed,
        "best_epoch": best_epoch,
        "training_duration_seconds": total_duration,
        "parameter_count": count_parameters(model),
        "checkpoint_size_bytes": _checkpoint_size(checkpoint_dir),
        "checkpoint": "checkpoint",
        "training_config": training_config,
        "experiment_config": run_config,
        "augmentation": {
            "transformation": "surrounding_whitespace",
            "selected_training_examples": len(augmentation_records),
            "tokenization_verified": True,
        }
        if method == "Augmentation KD"
        else None,
        "validation_metrics": best_validation_metrics,
        "test_metrics": test_metrics,
    }
    _atomic_json(
        {
            "status": "completed",
            "experiment": experiment,
            "seed": seed,
            "training_config": training_config,
            "history": history,
            "best_epoch": best_epoch,
            "training_duration_seconds": total_duration,
        },
        history_path,
    )
    _atomic_json(result, output_dir / "result.json")
    if last_checkpoint_path.exists():
        last_checkpoint_path.unlink()
    for best_state in output_dir.glob("best-epoch-*.pt"):
        best_state.unlink()
    return result
