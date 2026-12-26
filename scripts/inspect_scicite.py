"""Inspect SciCite, tokenize its original splits, and save reproducible outputs."""

import argparse
import json
from pathlib import Path
import sys
from typing import Any

from datasets import disable_progress_bar
from transformers import AutoTokenizer


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from distillation_intent_classification.data_loader import load_scicite_dataset
from distillation_intent_classification.preprocessing import (
    analyze_dataset,
    save_json,
    save_processed_dataset,
    summarize_tokenized_shapes,
    tokenize_dataset,
)


def load_config(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise FileNotFoundError(f"Data config not found: {path}") from error
    except json.JSONDecodeError as error:
        raise ValueError(f"Data config is not valid JSON: {path}") from error


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "data_config.json",
        help="Path to the JSON dataset preparation configuration.",
    )
    args = parser.parse_args()
    config = load_config(args.config)
    dataset_config = config["dataset"]
    tokenizer_config = config["tokenizer"]
    disable_progress_bar()

    dataset, available_configurations = load_scicite_dataset(
        repository=dataset_config["repository"],
        configuration=dataset_config["configuration"],
        revision=dataset_config["revision"],
        trust_remote_code=dataset_config["trust_remote_code"],
    )

    expected_splits = dataset_config["expected_splits"]
    if list(dataset.keys()) != expected_splits:
        raise ValueError(
            f"Expected original splits {expected_splits}, received {list(dataset.keys())}."
        )

    statistics = analyze_dataset(
        dataset,
        text_column=config["text_column"],
        label_column=config["label_column"],
        project_label_names=config["project_label_names"],
    )
    label_names = list(statistics["label_to_id"])
    if label_names != config["expected_label_names"]:
        raise ValueError(
            f"Dataset labels changed. Expected {config['expected_label_names']}, "
            f"received {label_names}."
        )

    invalid_rows = {
        split_name: split_stats["text_quality"]["invalid_text_rows"]
        for split_name, split_stats in statistics["splits"].items()
        if split_stats["text_quality"]["invalid_text_rows"]
    }
    invalid_labels = {
        split_name: split_stats["invalid_label_count"]
        for split_name, split_stats in statistics["splits"].items()
        if split_stats["invalid_label_count"]
    }
    if invalid_rows or invalid_labels:
        raise ValueError(
            "Dataset inspection found invalid text or labels. "
            f"Invalid text rows: {invalid_rows}; invalid labels: {invalid_labels}. "
            "No rows were silently removed."
        )

    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_config["repository"],
        revision=tokenizer_config["revision"],
        use_fast=True,
    )
    tokenized_dataset = tokenize_dataset(
        dataset,
        tokenizer=tokenizer,
        text_column=config["text_column"],
        max_length=config["max_sequence_length"],
    )
    tokenization_shapes = summarize_tokenized_shapes(
        tokenized_dataset,
        max_length=config["max_sequence_length"],
    )

    manifest = {
        "dataset_repository": dataset_config["repository"],
        "dataset_configuration": dataset_config["configuration"],
        "dataset_revision": dataset_config["revision"],
        "tokenizer_repository": tokenizer_config["repository"],
        "tokenizer_revision": tokenizer_config["revision"],
        "text_column": config["text_column"],
        "label_column": config["label_column"],
        "max_sequence_length": config["max_sequence_length"],
        "seed": config["seed"],
        "split_sizes": {
            split_name: len(split) for split_name, split in tokenized_dataset.items()
        },
    }
    processed_path = PROJECT_ROOT / config["processed_dataset_dir"]
    saved = save_processed_dataset(tokenized_dataset, processed_path, manifest)

    statistics["dataset"] = {
        "repository": dataset_config["repository"],
        "configuration": dataset_config["configuration"],
        "available_configurations": available_configurations,
        "revision": dataset_config["revision"],
        "version": str(dataset["train"].info.version),
    }
    statistics["tokenizer"] = {
        "repository": tokenizer_config["repository"],
        "revision": tokenizer_config["revision"],
        "max_sequence_length": config["max_sequence_length"],
        "padding": "max_length",
        "truncation": True,
        "seed": config["seed"],
        "randomness_used": False,
        "feature_shapes": tokenization_shapes,
    }
    statistics["processed_dataset"] = {
        "path": config["processed_dataset_dir"],
        "format": "Hugging Face DatasetDict (Arrow)",
        "saved_this_run": saved,
        "split_sizes": manifest["split_sizes"],
    }

    statistics_path = PROJECT_ROOT / config["statistics_file"]
    save_json(statistics, statistics_path)

    print(f"Dataset: {dataset_config['repository']} ({dataset_config['configuration']})")
    print(f"Dataset revision: {dataset_config['revision']}")
    print(f"Tokenizer: {tokenizer_config['repository']} ({tokenizer_config['revision']})")
    print(f"Label-to-ID: {statistics['label_to_id']}")
    for split_name, split_stats in statistics["splits"].items():
        print(
            f"{split_name}: {split_stats['num_examples']} examples; "
            f"classes={split_stats['class_distribution']}; "
            f"text_quality={split_stats['text_quality']}; "
            f"duplicate_text_rows={split_stats['duplicate_text_rows']}"
        )
    print(
        "Cross-split normalized sentence duplicates:",
        statistics["cross_split_duplicate_text_count"],
    )
    print("Tokenization feature shapes:", tokenization_shapes)
    print(
        "Example records:",
        json.dumps(
            {
                name: split_stats["sample_records"][:1]
                for name, split_stats in statistics["splits"].items()
            },
            ensure_ascii=True,
        ),
    )
    print(
        f"Processed dataset {'saved' if saved else 'already existed and matched'}: "
        f"{processed_path}"
    )
    print(f"Statistics saved: {statistics_path}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    main()
