"""Generate Module 1 teacher logits and run controlled model measurements."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import sys
import tempfile
from typing import Any

import torch
from datasets import DatasetDict, load_from_disk
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from distillation_intent_classification.measurement_harness import (
    benchmark_latency,
    evaluate_classification,
    measure_model_size,
)
from distillation_intent_classification.teacher_trainer import (
    collate_classification_batch,
    read_json,
    validate_processed_dataset,
)


def _progress(message: str) -> None:
    print(message, flush=True)


def _checkpoint_fingerprint(checkpoint_dir: Path) -> str:
    weight_files = sorted(checkpoint_dir.glob("*.safetensors"))
    weight_files.extend(sorted(checkpoint_dir.glob("pytorch_model*.bin")))
    if not weight_files:
        raise FileNotFoundError(f"No model weights found in {checkpoint_dir}.")

    digest = hashlib.sha256()
    for path in weight_files:
        digest.update(path.name.encode("utf-8"))
        with path.open("rb") as source:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(block)
    return digest.hexdigest()


def _validate_preparation_manifest(
    dataset_dir: Path,
    data_config: dict[str, Any],
    teacher_config: dict[str, Any],
) -> None:
    manifest_path = dataset_dir / "_preparation_manifest.json"
    manifest = read_json(manifest_path)
    expected = {
        "dataset_repository": data_config["dataset"]["repository"],
        "dataset_configuration": data_config["dataset"]["configuration"],
        "dataset_revision": data_config["dataset"]["revision"],
        "tokenizer_repository": data_config["tokenizer"]["repository"],
        "tokenizer_revision": data_config["tokenizer"]["revision"],
        "max_sequence_length": data_config["max_sequence_length"],
        "seed": data_config["seed"],
        "split_sizes": teacher_config["expected_split_sizes"],
    }
    differences = {
        key: (manifest.get(key), expected_value)
        for key, expected_value in expected.items()
        if manifest.get(key) != expected_value
    }
    if differences:
        raise ValueError(
            "Processed dataset manifest differs from the pinned configuration: "
            f"{differences}"
        )


def _verify_teacher_model(
    model: torch.nn.Module,
    teacher_config: dict[str, Any],
) -> None:
    config = model.config
    expected_labels = {
        item["id"]: item["display_name"] for item in teacher_config["classes"]
    }
    actual_labels = {
        int(label_id): str(label) for label_id, label in config.id2label.items()
    }
    if actual_labels != expected_labels:
        raise ValueError(
            f"Teacher labels {actual_labels} do not match {expected_labels}."
        )
    expected_architecture = {
        "model_type": "bert",
        "num_labels": 3,
        "hidden_size": 768,
        "num_hidden_layers": 12,
        "num_attention_heads": 12,
        "intermediate_size": 3072,
    }
    differences = {
        key: (getattr(config, key, None), expected)
        for key, expected in expected_architecture.items()
        if getattr(config, key, None) != expected
    }
    if differences:
        raise ValueError(f"Teacher checkpoint architecture mismatch: {differences}")


def _model_input_batch(
    batch: dict[str, torch.Tensor],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    return {
        key: value.to(device)
        for key, value in batch.items()
        if key in {"input_ids", "attention_mask", "token_type_ids"}
    }


def _cache_metadata(
    model: torch.nn.Module,
    *,
    checkpoint_hash: str,
    data_config: dict[str, Any],
    teacher_config: dict[str, Any],
    tensor_shape: list[int],
) -> dict[str, Any]:
    config = model.config
    return {
        "model_name": teacher_config["model_repository"],
        "model_revision": teacher_config["model_revision"],
        "teacher_checkpoint_sha256": checkpoint_hash,
        "dataset": data_config["dataset"]["repository"],
        "dataset_configuration": data_config["dataset"]["configuration"],
        "dataset_revision": data_config["dataset"]["revision"],
        "tokenizer": data_config["tokenizer"]["repository"],
        "tokenizer_revision": data_config["tokenizer"]["revision"],
        "source_split": "train",
        "example_count": tensor_shape[0],
        "number_of_classes": config.num_labels,
        "sequence_length": data_config["max_sequence_length"],
        "tensor_shape": tensor_shape,
        "tensor_dtype": "float32",
        "generation_device": "cpu",
        "labels": [
            {"id": item["id"], "name": item["display_name"]}
            for item in teacher_config["classes"]
        ],
        "model_configuration": {
            key: getattr(config, key)
            for key in (
                "model_type",
                "hidden_size",
                "num_hidden_layers",
                "num_attention_heads",
                "intermediate_size",
                "num_labels",
            )
        },
    }


def _generate_logits(
    model: torch.nn.Module,
    train_split,
    device: torch.device,
    batch_size: int,
) -> torch.Tensor:
    loader = DataLoader(
        train_split,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_classification_batch,
    )
    batches = []
    model.eval()
    with torch.inference_mode():
        for batch_index, batch in enumerate(loader, start=1):
            outputs = model(**_model_input_batch(batch, device))
            logits = outputs.logits.detach().to(device="cpu", dtype=torch.float32)
            if logits.ndim != 2 or logits.shape[1] != 3:
                raise ValueError(f"Teacher returned unexpected logits shape {logits.shape}.")
            if not torch.isfinite(logits).all():
                raise ValueError("Teacher returned non-finite logits.")
            batches.append(logits)
            if batch_index % 100 == 0:
                _progress(f"Generated teacher logits for {batch_index * batch_size} train rows.")
    if not batches:
        raise ValueError("Training split produced no logits.")
    return torch.cat(batches, dim=0).contiguous()


def _verify_saved_cache(
    cache_dir: Path,
    expected_metadata: dict[str, Any],
) -> torch.Tensor:
    logits_path = cache_dir / "train_logits.pt"
    metadata_path = cache_dir / "cache_metadata.json"
    if not logits_path.is_file() or not metadata_path.is_file():
        raise FileExistsError(
            f"Refusing to overwrite incomplete existing cache at {cache_dir}."
        )
    metadata = read_json(metadata_path)
    for key in (
        "model_name",
        "model_revision",
        "teacher_checkpoint_sha256",
        "dataset",
        "dataset_revision",
        "source_split",
        "example_count",
        "number_of_classes",
        "sequence_length",
        "tensor_shape",
    ):
        if metadata.get(key) != expected_metadata.get(key):
            raise ValueError(
                f"Existing cache metadata does not match at {key!r}; "
                "the cache will not be overwritten."
            )
    logits = torch.load(logits_path, map_location="cpu", weights_only=True)
    if not isinstance(logits, torch.Tensor):
        raise TypeError("Existing teacher logit cache is not a tensor.")
    if list(logits.shape) != expected_metadata["tensor_shape"]:
        raise ValueError(f"Existing logit cache has unexpected shape {logits.shape}.")
    if logits.dtype != torch.float32 or not torch.isfinite(logits).all():
        raise ValueError("Existing logit cache must contain finite FP32 values.")
    return logits


def _write_cache(
    logits: torch.Tensor,
    metadata: dict[str, Any],
    cache_dir: Path,
) -> None:
    if cache_dir.exists():
        raise FileExistsError(
            f"Refusing to overwrite an existing teacher cache: {cache_dir}"
        )
    cache_dir.parent.mkdir(parents=True, exist_ok=True)
    staging_dir = Path(
        tempfile.mkdtemp(prefix=".teacher-cache-stage-", dir=cache_dir.parent)
    )
    try:
        torch.save(logits, staging_dir / "train_logits.pt")
        (staging_dir / "cache_metadata.json").write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        saved = torch.load(
            staging_dir / "train_logits.pt",
            map_location="cpu",
            weights_only=True,
        )
        if list(saved.shape) != metadata["tensor_shape"]:
            raise ValueError("Saved logits failed shape verification.")
        if saved.dtype != torch.float32 or not torch.isfinite(saved).all():
            raise ValueError("Saved logits failed dtype or finiteness verification.")
        os.rename(staging_dir, cache_dir)
    except Exception:
        shutil.rmtree(staging_dir)
        raise


def _evaluate(
    model: torch.nn.Module,
    split,
    device: torch.device,
    class_names: list[str],
) -> dict[str, Any]:
    loader = DataLoader(
        split,
        batch_size=16,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_classification_batch,
    )
    references = []
    predictions = []
    model.eval()
    with torch.inference_mode():
        for batch in loader:
            labels = batch["labels"]
            logits = model(**_model_input_batch(batch, device)).logits
            references.extend(labels.tolist())
            predictions.extend(logits.argmax(dim=-1).cpu().tolist())
    return evaluate_classification(references, predictions, class_names)


def _compare_saved_metrics(
    saved: dict[str, Any],
    observed: dict[str, Any],
) -> dict[str, Any]:
    keys = ("accuracy", "macro_precision", "macro_recall", "macro_f1")
    aggregate = {
        key: {
            "saved": saved[key],
            "observed_fp32": observed[key],
            "match": saved[key] == observed[key],
        }
        for key in keys
    }
    per_class_match = saved["per_class"] == observed["per_class"]
    confusion_match = saved["confusion_matrix"] == observed["confusion_matrix"]
    return {
        "aggregate": aggregate,
        "per_class_match": per_class_match,
        "confusion_matrix_match": confusion_match,
        "all_match": (
            all(item["match"] for item in aggregate.values())
            and per_class_match
            and confusion_match
        ),
    }


def _hardware_information() -> dict[str, Any]:
    cuda_available = torch.cuda.is_available()
    cpu_model = platform.processor()
    if platform.system() == "Windows":
        try:
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as processor_key:
                cpu_model = str(
                    winreg.QueryValueEx(processor_key, "ProcessorNameString")[0]
                ).strip()
        except OSError as error:
            raise RuntimeError(
                "Unable to read the Windows CPU model from the registry."
            ) from error
    return {
        "operating_system": f"{platform.system()} {platform.release()}",
        "cpu_model": cpu_model or "unavailable",
        "logical_cpu_count": os.cpu_count(),
        "python_version": platform.python_version(),
        "pytorch_version": str(torch.__version__),
        "cuda_available": cuda_available,
        "cuda_version": torch.version.cuda,
        "cuda_device": torch.cuda.get_device_name(0) if cuda_available else None,
    }


def run(results_path: Path) -> dict[str, Any]:
    cache_dir = PROJECT_ROOT / "cache" / "teacher_cache"
    if results_path.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing measurement results: {results_path}"
        )

    _progress("Loading project configurations and saved teacher metrics.")
    teacher_config = read_json(PROJECT_ROOT / "configs" / "teacher_config.json")
    data_config = read_json(PROJECT_ROOT / "configs" / "data_config.json")
    metrics_path = PROJECT_ROOT / "teacher_outputs" / "metrics.json"
    saved_metrics = read_json(metrics_path)
    checkpoint_dir = (
        PROJECT_ROOT / "teacher_outputs" / "artifacts" / "best_model"
    )
    dataset_dir = PROJECT_ROOT / data_config["processed_dataset_dir"]
    _progress("Validating the processed dataset manifest.")
    _validate_preparation_manifest(dataset_dir, data_config, teacher_config)

    _progress("Loading and validating the processed SciCite splits.")
    dataset = load_from_disk(str(dataset_dir))
    if not isinstance(dataset, DatasetDict):
        raise TypeError(f"Expected a saved DatasetDict at {dataset_dir}.")
    id_to_label = validate_processed_dataset(dataset, data_config, teacher_config)
    expected_train_count = teacher_config["expected_split_sizes"]["train"]
    if expected_train_count != 8194 or len(dataset["train"]) != 8194:
        raise ValueError("The training split must contain exactly 8,194 examples.")

    _progress("Loading the existing local teacher checkpoint (no training).")
    model = AutoModelForSequenceClassification.from_pretrained(
        str(checkpoint_dir),
        local_files_only=True,
    )
    _verify_teacher_model(model, teacher_config)
    model.float()
    _progress("Verifying teacher architecture and fingerprinting checkpoint weights.")
    checkpoint_hash = _checkpoint_fingerprint(checkpoint_dir)
    class_names = [id_to_label[index] for index in sorted(id_to_label)]
    cache_metadata = _cache_metadata(
        model,
        checkpoint_hash=checkpoint_hash,
        data_config=data_config,
        teacher_config=teacher_config,
        tensor_shape=[expected_train_count, 3],
    )

    if cache_dir.exists():
        _progress("Verifying existing train-only logits cache.")
        logits = _verify_saved_cache(cache_dir, cache_metadata)
        cache_status = "verified_existing"
    else:
        _progress("Generating FP32 teacher logits from the training split only.")
        logits = _generate_logits(
            model,
            dataset["train"],
            torch.device("cpu"),
            batch_size=8,
        )
        if list(logits.shape) != [8194, 3]:
            raise ValueError(f"Expected cache shape (8194, 3), got {tuple(logits.shape)}.")
        _write_cache(logits, cache_metadata, cache_dir)
        cache_status = "generated_and_verified"

    cpu = torch.device("cpu")
    model.to(cpu)
    _progress("Evaluating the existing teacher checkpoint on the saved test split.")
    observed_test_metrics = _evaluate(model, dataset["test"], cpu, class_names)
    metrics_comparison = _compare_saved_metrics(
        saved_metrics["test_metrics"],
        observed_test_metrics,
    )

    model_size = measure_model_size(model, checkpoint_dir)
    test_loader = DataLoader(
        dataset["test"],
        batch_size=1,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_classification_batch,
    )
    _progress("Running CPU latency benchmark: 50 warmups and 500 timed batch-1 iterations.")
    cpu_benchmark = benchmark_latency(
        model,
        test_loader,
        cpu,
        batch_size=1,
        warmup=50,
        repeats=500,
    )
    if torch.cuda.is_available():
        _progress("CUDA is available; running its separate latency benchmark.")
        cuda = torch.device("cuda")
        model.to(cuda)
        gpu_benchmark: dict[str, Any] = benchmark_latency(
            model,
            test_loader,
            cuda,
            batch_size=1,
            warmup=50,
            repeats=500,
        )
        model.to(cpu)
        gpu_status = "completed"
    else:
        _progress("CUDA is unavailable; GPU benchmark will be recorded as pending.")
        gpu_benchmark = {
            "status": "pending",
            "reason": "The installed PyTorch build has no CUDA support or available CUDA device.",
        }
        gpu_status = "pending"

    result = {
        "status": "completed",
        "cache": {
            "status": cache_status,
            "path": "cache/teacher_cache/train_logits.pt",
            "metadata_path": "cache/teacher_cache/cache_metadata.json",
            "source_split": "train",
            "example_count": int(logits.shape[0]),
            "tensor_shape": list(logits.shape),
            "tensor_dtype": str(logits.dtype),
            "all_values_finite": bool(torch.isfinite(logits).all()),
            "number_of_classes": 3,
        },
        "teacher": {
            "checkpoint": "teacher_outputs/artifacts/best_model",
            "checkpoint_sha256": checkpoint_hash,
            "best_epoch": saved_metrics["best_epoch"],
            "saved_test_metrics": saved_metrics["test_metrics"],
            "observed_fp32_test_metrics": observed_test_metrics,
            "saved_metric_comparison": metrics_comparison,
            "model_size": model_size,
        },
        "benchmark": {
            "precision": "FP32",
            "mode": "evaluation",
            "gradients_enabled": False,
            "test_example_count": len(dataset["test"]),
            "sequence_length": data_config["max_sequence_length"],
            "warmup_iterations": 50,
            "timed_iterations": 500,
            "batch_size": 1,
            "hardware": _hardware_information(),
            "cpu": cpu_benchmark,
            "gpu_status": gpu_status,
            "gpu": gpu_benchmark,
        },
    }
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with results_path.open("x", encoding="utf-8", newline="\n") as output:
        json.dump(result, output, indent=2, ensure_ascii=False)
        output.write("\n")
    _progress(f"Saved Module 1 measurement results to {results_path}.")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-path",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "module1" / "measurement_results.json",
        help="New results JSON path; existing files are never overwritten.",
    )
    args = parser.parse_args()
    results_path = (
        args.results_path
        if args.results_path.is_absolute()
        else PROJECT_ROOT / args.results_path
    )
    result = run(results_path)
    print(
        "Module 1 completed: "
        f"cache={result['cache']['tensor_shape']} "
        f"CPU average latency={result['benchmark']['cpu']['average_latency_ms']:.3f} ms "
        f"GPU={result['benchmark']['gpu_status']}"
    )


if __name__ == "__main__":
    main()
