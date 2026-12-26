"""Dataset inspection, tokenization, and safe persistence helpers."""

from collections import Counter, defaultdict
import json
from pathlib import Path
from typing import Any

from datasets import ClassLabel, DatasetDict, load_from_disk


def analyze_dataset(
    dataset: DatasetDict,
    text_column: str,
    label_column: str,
    project_label_names: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Summarize labels, text quality, duplicates, and original split membership."""
    if not dataset:
        raise ValueError("The dataset has no splits.")

    first_split = next(iter(dataset.values()))
    for column in (text_column, label_column):
        if column not in first_split.column_names:
            raise ValueError(
                f"Required column {column!r} is missing. "
                f"Available columns: {first_split.column_names}"
            )

    label_feature = first_split.features[label_column]
    if not isinstance(label_feature, ClassLabel):
        raise TypeError(
            f"Expected {label_column!r} to use a ClassLabel feature, "
            f"got {type(label_feature).__name__}."
        )

    label_to_id = {
        label_name: label_id
        for label_id, label_name in enumerate(label_feature.names)
    }
    valid_label_ids = set(label_to_id.values())
    split_statistics: dict[str, Any] = {}
    text_locations: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for split_name, split in dataset.items():
        for column in (text_column, label_column):
            if column not in split.column_names:
                raise ValueError(
                    f"Required column {column!r} is missing from split {split_name!r}."
                )

        label_counts = Counter()
        text_quality = {
            "missing": 0,
            "non_string": 0,
            "empty_or_whitespace": 0,
            "replacement_character": 0,
            "null_character": 0,
            "invalid_text_rows": 0,
        }
        invalid_label_count = 0
        exact_text_counts: Counter[str] = Counter()
        normalized_text_counts: Counter[str] = Counter()
        invalid_rows: set[int] = set()

        for row_index, row in enumerate(split):
            label_id = row[label_column]
            if label_id in valid_label_ids:
                label_counts[label_id] += 1
            else:
                invalid_label_count += 1

            text = row[text_column]
            if text is None:
                text_quality["missing"] += 1
                invalid_rows.add(row_index)
                continue
            if not isinstance(text, str):
                text_quality["non_string"] += 1
                invalid_rows.add(row_index)
                continue

            exact_text_counts[text] += 1
            if not text.strip():
                text_quality["empty_or_whitespace"] += 1
                invalid_rows.add(row_index)

            has_replacement_character = "\ufffd" in text
            has_null_character = "\x00" in text
            if has_replacement_character:
                text_quality["replacement_character"] += 1
                invalid_rows.add(row_index)
            if has_null_character:
                text_quality["null_character"] += 1
                invalid_rows.add(row_index)

            normalized_text = text.strip().casefold()
            if normalized_text:
                normalized_text_counts[normalized_text] += 1
                text_locations[normalized_text].append(
                    {
                        "split": split_name,
                        "row_index": row_index,
                        "label_id": label_id,
                        "label": (
                            label_feature.int2str(label_id)
                            if label_id in valid_label_ids
                            else None
                        ),
                        "citation_pair_id": row.get("id"),
                        "text_preview": text[:240],
                    }
                )

        class_distribution = {}
        for label_name, label_id in label_to_id.items():
            count = label_counts.get(label_id, 0)
            class_distribution[label_name] = {
                "id": label_id,
                "count": count,
                "percentage": round(100 * count / len(split), 4) if len(split) else 0.0,
            }

        minority_label = min(
            label_to_id,
            key=lambda name: class_distribution[name]["count"],
        )
        text_quality["invalid_text_rows"] = len(invalid_rows)

        samples = []
        for row_index in range(min(2, len(split))):
            row = split[row_index]
            label_id = row[label_column]
            text = row[text_column]
            samples.append(
                {
                    "row_index": row_index,
                    "label_id": label_id,
                    "label": (
                        label_feature.int2str(label_id)
                        if label_id in valid_label_ids
                        else None
                    ),
                    "citation_pair_id": row.get("id"),
                    "text": text[:240] if isinstance(text, str) else text,
                }
            )

        split_statistics[split_name] = {
            "num_examples": len(split),
            "columns": split.column_names,
            "features": {name: str(feature) for name, feature in split.features.items()},
            "class_distribution": class_distribution,
            "minority_class": {
                "name": minority_label,
                "project_name": (project_label_names or {}).get(
                    minority_label, minority_label
                ),
                "count": class_distribution[minority_label]["count"],
                "percentage": class_distribution[minority_label]["percentage"],
            },
            "invalid_label_count": invalid_label_count,
            "text_quality": text_quality,
            "duplicate_text_rows": {
                "exact": sum(count - 1 for count in exact_text_counts.values()),
                "normalized_trimmed_casefolded": sum(
                    count - 1 for count in normalized_text_counts.values()
                ),
            },
            "sample_records": samples,
        }

    cross_split_duplicates = []
    for records in text_locations.values():
        records_by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for record in records:
            records_by_split[record["split"]].append(record)
        if len(records_by_split) > 1:
            cross_split_duplicates.append(
                {
                    "split_occurrences": {
                        split_name: split_records
                        for split_name, split_records in records_by_split.items()
                    }
                }
            )

    return {
        "columns": first_split.column_names,
        "text_column": text_column,
        "label_column": label_column,
        "label_to_id": label_to_id,
        "project_label_names": project_label_names or {},
        "splits": split_statistics,
        "cross_split_duplicate_text_count": len(cross_split_duplicates),
        "cross_split_duplicate_texts": cross_split_duplicates,
    }


def tokenize_dataset(
    dataset: DatasetDict,
    tokenizer: Any,
    text_column: str,
    max_length: int,
) -> DatasetDict:
    """Tokenize every existing split without changing split names or row counts."""
    if max_length <= 0:
        raise ValueError("max_length must be a positive integer.")

    for split_name, split in dataset.items():
        if text_column not in split.column_names:
            raise ValueError(
                f"Text column {text_column!r} is missing from split {split_name!r}."
            )

    def tokenize_batch(batch: dict[str, list[str]]) -> dict[str, Any]:
        texts = batch[text_column]
        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError(
                f"Split contains missing, non-string, or empty values in "
                f"{text_column!r}; inspect and resolve them before tokenization."
            )
        return tokenizer(
            texts,
            padding="max_length",
            truncation=True,
            max_length=max_length,
        )

    tokenized = dataset.map(
        tokenize_batch,
        batched=True,
        desc="Tokenizing SciCite splits",
    )
    if list(tokenized.keys()) != list(dataset.keys()):
        raise RuntimeError("Tokenization unexpectedly changed the split names.")
    for split_name in dataset:
        if len(tokenized[split_name]) != len(dataset[split_name]):
            raise RuntimeError(
                f"Tokenization unexpectedly changed the row count in {split_name!r}."
            )
    return tokenized


def summarize_tokenized_shapes(
    dataset: DatasetDict,
    max_length: int,
) -> dict[str, Any]:
    """Check that saved token fields have the expected fixed sequence length."""
    token_columns = [
        column
        for column in ("input_ids", "attention_mask", "token_type_ids")
        if column in next(iter(dataset.values())).column_names
    ]
    if not {"input_ids", "attention_mask"}.issubset(token_columns):
        raise ValueError(
            "Tokenized data must include both input_ids and attention_mask."
        )

    shapes = {}
    for split_name, split in dataset.items():
        for column in token_columns:
            wrong_length = sum(
                len(row[column]) != max_length
                for row in split
            )
            if wrong_length:
                raise ValueError(
                    f"{wrong_length} rows in {split_name!r} have an unexpected "
                    f"{column!r} length (expected {max_length})."
                )
        shapes[split_name] = {
            column: [len(split), max_length]
            for column in token_columns
        }
    return shapes


def save_processed_dataset(
    dataset: DatasetDict,
    output_dir: Path,
    manifest: dict[str, Any],
) -> bool:
    """Save Arrow data, or safely reuse an existing matching preparation."""
    output_dir = Path(output_dir)
    manifest_path = output_dir / "_preparation_manifest.json"

    if output_dir.exists():
        if not output_dir.is_dir():
            raise FileExistsError(f"Dataset output path is not a directory: {output_dir}")
        if not manifest_path.is_file():
            raise FileExistsError(
                f"{output_dir} already exists without a preparation manifest. "
                "It was not overwritten; inspect it or choose a new output path."
            )
        existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing_manifest != manifest:
            raise FileExistsError(
                f"{output_dir} contains a different dataset preparation. "
                "It was not overwritten; choose a new output path."
            )
        existing = load_from_disk(str(output_dir))
        if not isinstance(existing, DatasetDict):
            raise TypeError(f"Expected a DatasetDict at {output_dir}.")
        if {
            split_name: len(split) for split_name, split in existing.items()
        } != {
            split_name: len(split) for split_name, split in dataset.items()
        }:
            raise ValueError(
                f"Saved dataset at {output_dir} does not match its manifest."
            )
        return False

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    dataset.save_to_disk(str(output_dir))
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return True


def save_json(data: dict[str, Any], output_path: Path) -> None:
    """Write JSON as UTF-8, replacing the destination only after a full write."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(output_path.name + ".tmp")
    temporary_path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary_path.replace(output_path)
