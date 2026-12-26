"""Generate or verify the sharded, train-only SciCite teacher-output cache."""

import argparse
import hashlib
from pathlib import Path
import random
import sys
from typing import Any

import torch
from datasets import DatasetDict, load_from_disk
from transformers import AutoModelForSequenceClassification


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from distillation_intent_classification.teacher_output_cache import (
    LABEL_TO_ID,
    TEACHER_HIDDEN_LAYERS,
    generate_teacher_output_cache,
    verify_teacher_output_cache,
)
from distillation_intent_classification.teacher_trainer import (
    read_json,
    validate_processed_dataset,
)


def _resolve_path(value: str | Path, project_root: Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else project_root / path


def _checkpoint_fingerprint(checkpoint_dir: Path) -> str:
    if not checkpoint_dir.is_dir():
        raise FileNotFoundError(f"Teacher checkpoint directory not found: {checkpoint_dir}")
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


def _verify_preparation_manifest(
    dataset_dir: Path,
    data_config: dict[str, Any],
    expected_sizes: dict[str, int],
) -> None:
    manifest_path = dataset_dir / "_preparation_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Processed dataset preparation manifest not found: {manifest_path}"
        )
    manifest = read_json(manifest_path)
    expected = {
        "dataset_repository": data_config["dataset"]["repository"],
        "dataset_configuration": data_config["dataset"]["configuration"],
        "dataset_revision": data_config["dataset"]["revision"],
        "tokenizer_repository": data_config["tokenizer"]["repository"],
        "tokenizer_revision": data_config["tokenizer"]["revision"],
        "max_sequence_length": data_config["max_sequence_length"],
        "seed": data_config["seed"],
        "split_sizes": expected_sizes,
    }
    differences = {
        key: (manifest.get(key), value)
        for key, value in expected.items()
        if manifest.get(key) != value
    }
    if differences:
        raise ValueError(
            "Processed dataset manifest does not match the pinned configuration: "
            f"{differences}"
        )


def _seed_runtime(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _verify_teacher_labels(model: torch.nn.Module) -> None:
    actual_labels = {
        int(label_id): str(label)
        for label_id, label in model.config.id2label.items()
    }
    expected_labels = {label_id: label for label, label_id in LABEL_TO_ID.items()}
    if actual_labels != expected_labels:
        raise ValueError(
            f"Teacher label mapping {actual_labels} does not match "
            f"the project mapping {expected_labels}."
        )
    if (
        model.config.model_type != "bert"
        or model.config.num_labels != 3
        or model.config.hidden_size != 768
        or model.config.num_hidden_layers != 12
        or model.config.num_attention_heads != 12
        or model.config.intermediate_size != 3072
    ):
        raise ValueError("Teacher architecture differs from the verified SciBERT teacher.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "teacher_cache_config.json",
        help="Path to the teacher-cache JSON configuration.",
    )
    parser.add_argument(
        "--teacher-checkpoint",
        type=Path,
        help="Local fine-tuned teacher directory; remote model loading is disabled.",
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        help="Override the processed dataset path.",
    )
    parser.add_argument("--output-dir", type=Path, help="Override the cache output path.")
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Inference device (default: CUDA when available, otherwise CPU).",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify a completed cache without loading the dataset or teacher.",
    )
    args = parser.parse_args()
    cache_config_path = _resolve_path(args.config, PROJECT_ROOT)
    cache_config = read_json(cache_config_path)

    output_dir = _resolve_path(
        args.output_dir or cache_config["output_dir"],
        PROJECT_ROOT,
    )
    if args.verify_only:
        manifest = verify_teacher_output_cache(output_dir)
        print(
            f"Verified {manifest['completed_example_count']} training examples "
            f"across {len(manifest['shards'])} shards at {output_dir}"
        )
        return

    teacher_config_path = _resolve_path(
        cache_config["teacher_config_path"],
        PROJECT_ROOT,
    )
    data_config_path = _resolve_path(cache_config["data_config_path"], PROJECT_ROOT)
    teacher_config = read_json(teacher_config_path)
    data_config = read_json(data_config_path)

    expected_layers = list(TEACHER_HIDDEN_LAYERS)
    if cache_config["selected_teacher_layers"] != expected_layers:
        raise ValueError("Cache configuration changes the approved teacher layers.")
    if cache_config["label_to_id"] != LABEL_TO_ID:
        raise ValueError("Cache configuration changes the approved label mapping.")
    if cache_config["max_sequence_length"] != data_config["max_sequence_length"]:
        raise ValueError("Cache and preprocessing sequence lengths do not match.")
    if (
        cache_config["seed"] != data_config["seed"]
        or cache_config["seed"] != teacher_config["seed"]
    ):
        raise ValueError("Cache, data and teacher random seeds must match.")
    if teacher_config["model_revision"] != data_config["tokenizer"]["revision"]:
        raise ValueError("Teacher and tokenizer revisions do not match.")
    if teacher_config["model_repository"] != data_config["tokenizer"]["repository"]:
        raise ValueError("Teacher and tokenizer repositories do not match.")

    expected_sizes = {
        name: int(count)
        for name, count in teacher_config["expected_split_sizes"].items()
    }
    if expected_sizes.get("train") != cache_config["expected_train_examples"]:
        raise ValueError("Configured cache count differs from the expected train size.")
    dataset_dir = _resolve_path(
        args.dataset_dir
        or cache_config.get("processed_dataset_dir")
        or data_config["processed_dataset_dir"],
        PROJECT_ROOT,
    )
    _verify_preparation_manifest(dataset_dir, data_config, expected_sizes)
    dataset = load_from_disk(str(dataset_dir))
    if not isinstance(dataset, DatasetDict):
        raise TypeError(f"Expected a saved DatasetDict at {dataset_dir}.")
    validate_processed_dataset(dataset, data_config, teacher_config)
    if len(dataset["train"]) != cache_config["expected_train_examples"]:
        raise ValueError("Training split size differs from the approved 8,194 examples.")
    if cache_config["id_column"] not in dataset["train"].column_names:
        raise ValueError(
            f"Stable example ID column {cache_config['id_column']!r} is missing."
        )

    checkpoint_dir = args.teacher_checkpoint or cache_config.get("teacher_checkpoint")
    if checkpoint_dir is None:
        parser.error(
            "provide --teacher-checkpoint pointing to the verified local best_model directory"
        )
    checkpoint_dir = _resolve_path(checkpoint_dir, PROJECT_ROOT)
    checkpoint_hash = _checkpoint_fingerprint(checkpoint_dir)
    _seed_runtime(cache_config["seed"])

    model = AutoModelForSequenceClassification.from_pretrained(
        str(checkpoint_dir),
        local_files_only=True,
    )
    _verify_teacher_labels(model)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    device = torch.device(
        "cuda"
        if args.device == "cuda"
        or (args.device == "auto" and torch.cuda.is_available())
        else "cpu"
    )
    model.to(device)

    metadata = {
        "source_split": "train",
        "example_count": len(dataset["train"]),
        "teacher_checkpoint": str(checkpoint_dir.resolve()),
        "teacher_checkpoint_sha256": checkpoint_hash,
        "model_repository": teacher_config["model_repository"],
        "model_revision": teacher_config["model_revision"],
        "tokenizer_repository": data_config["tokenizer"]["repository"],
        "tokenizer_revision": data_config["tokenizer"]["revision"],
        "dataset_repository": data_config["dataset"]["repository"],
        "dataset_configuration": data_config["dataset"]["configuration"],
        "dataset_revision": data_config["dataset"]["revision"],
        "selected_teacher_layers": expected_layers,
        "max_sequence_length": cache_config["max_sequence_length"],
        "logits_precision": cache_config["logits_precision"],
        "hidden_states_precision": cache_config["hidden_states_precision"],
        "seed": cache_config["seed"],
        "label_to_id": LABEL_TO_ID,
        "id_column": cache_config["id_column"],
        "label_column": data_config["label_column"],
        "teacher_compute_dtype": str(next(model.parameters()).dtype),
    }
    manifest = generate_teacher_output_cache(
        model,
        dataset["train"],
        output_dir,
        metadata,
        batch_size=cache_config["batch_size"],
        shard_size=cache_config["shard_size"],
        id_column=cache_config["id_column"],
        label_column=data_config["label_column"],
    )
    print(
        f"Verified teacher cache: {manifest['completed_example_count']} training "
        f"examples, {len(manifest['shards'])} shards, output={output_dir}"
    )


if __name__ == "__main__":
    main()
