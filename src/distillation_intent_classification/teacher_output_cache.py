"""Deterministic, sharded cache generation for frozen teacher outputs."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping

import torch


CACHE_FORMAT_VERSION = 1
TEACHER_HIDDEN_LAYERS = (0, 2, 4, 7, 9, 11)
LABEL_TO_ID = {
    "Method": 0,
    "Background": 1,
    "Result comparison": 2,
}


def _canonical_json(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def _write_json_atomic(value: dict[str, Any], path: Path) -> None:
    temporary_path = path.with_name(path.name + ".tmp")
    with temporary_path.open("w", encoding="utf-8", newline="\n") as output:
        json.dump(value, output, ensure_ascii=False, indent=2, sort_keys=True)
        output.write("\n")
        output.flush()
    temporary_path.replace(path)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _source_batch(
    dataset: Any,
    start: int,
    stop: int,
    *,
    id_column: str,
    label_column: str,
    max_sequence_length: int,
    include_token_type_ids: bool,
) -> dict[str, Any]:
    batch = dataset[start:stop]
    if not isinstance(batch, Mapping):
        raise TypeError("The training dataset must support batched column indexing.")

    required_columns = (id_column, label_column, "input_ids", "attention_mask")
    missing_columns = [column for column in required_columns if column not in batch]
    if missing_columns:
        raise ValueError(f"Training data is missing columns: {missing_columns}.")
    if include_token_type_ids and "token_type_ids" not in batch:
        raise ValueError("Training data is missing its configured token_type_ids.")

    example_ids = list(batch[id_column])
    labels = [int(label) for label in batch[label_column]]
    input_ids = [list(map(int, row)) for row in batch["input_ids"]]
    attention_mask = [list(map(int, row)) for row in batch["attention_mask"]]
    token_type_ids = (
        [list(map(int, row)) for row in batch["token_type_ids"]]
        if include_token_type_ids
        else None
    )
    count = stop - start

    if any(len(values) != count for values in (example_ids, labels, input_ids, attention_mask)):
        raise ValueError(f"Dataset returned an incomplete batch at row {start}.")
    if any(not isinstance(example_id, str) or not example_id for example_id in example_ids):
        raise ValueError("Every training example must have a non-empty string ID.")
    if any(label not in LABEL_TO_ID.values() for label in labels):
        raise ValueError("Training labels must use the finalized IDs 0, 1 and 2.")

    token_fields = [input_ids, attention_mask]
    if token_type_ids is not None:
        token_fields.append(token_type_ids)
    for field in token_fields:
        if len(field) != count or any(
            len(tokens) != max_sequence_length for tokens in field
        ):
            raise ValueError(
                f"Every token field must have length {max_sequence_length} "
                f"at dataset row {start}."
            )

    source = {
        "example_ids": example_ids,
        "labels": labels,
        "input_ids": input_ids,
        "attention_mask": attention_mask,
    }
    if token_type_ids is not None:
        source["token_type_ids"] = token_type_ids
    return source


def _source_fingerprint(source: dict[str, Any]) -> str:
    return hashlib.sha256(_canonical_json(source)).hexdigest()


def _prepare_shards(
    dataset: Any,
    *,
    shard_size: int,
    id_column: str,
    label_column: str,
    max_sequence_length: int,
    include_token_type_ids: bool,
) -> tuple[list[dict[str, Any]], str]:
    records = []
    seen_ids: set[str] = set()
    dataset_digest = hashlib.sha256()
    count = len(dataset)

    for shard_index, start in enumerate(range(0, count, shard_size)):
        stop = min(start + shard_size, count)
        source = _source_batch(
            dataset,
            start,
            stop,
            id_column=id_column,
            label_column=label_column,
            max_sequence_length=max_sequence_length,
            include_token_type_ids=include_token_type_ids,
        )
        duplicates = seen_ids.intersection(source["example_ids"])
        if duplicates:
            raise ValueError(
                f"Training example IDs are not unique; duplicate IDs include "
                f"{sorted(duplicates)[:5]}."
            )
        seen_ids.update(source["example_ids"])
        input_fingerprint = _source_fingerprint(source)
        dataset_digest.update(
            f"{start}:{stop - start}:{input_fingerprint}\n".encode("ascii")
        )
        records.append(
            {
                "shard_index": shard_index,
                "filename": f"shard-{shard_index:05d}.pt",
                "start_index": start,
                "example_count": stop - start,
                "input_fingerprint": input_fingerprint,
                "status": "pending",
                "sha256": None,
            }
        )

    if count == 0:
        raise ValueError("The training split is empty.")
    return records, dataset_digest.hexdigest()


def _cache_metadata(
    teacher: torch.nn.Module,
    metadata: dict[str, Any],
    *,
    batch_size: int,
    shard_size: int,
    include_token_type_ids: bool,
    dataset_fingerprint: str,
) -> dict[str, Any]:
    config = teacher.config
    required_fields = (
        "teacher_checkpoint",
        "teacher_checkpoint_sha256",
        "model_revision",
        "tokenizer_revision",
        "dataset_revision",
        "max_sequence_length",
        "example_count",
        "seed",
    )
    missing_fields = [
        field for field in required_fields if metadata.get(field) in (None, "")
    ]
    if missing_fields:
        raise ValueError(f"Cache metadata is missing fields: {missing_fields}.")
    if getattr(config, "model_type", None) != "bert":
        raise ValueError("Teacher output caching requires a BERT model.")
    if getattr(config, "num_labels", None) != 3:
        raise ValueError("Teacher must have exactly three classification labels.")
    if getattr(config, "num_hidden_layers", 0) <= max(TEACHER_HIDDEN_LAYERS):
        raise ValueError("Teacher does not contain all selected encoder layers.")
    if getattr(config, "max_position_embeddings", 0) < metadata["max_sequence_length"]:
        raise ValueError("Teacher cannot accept the configured sequence length.")
    if metadata.get("source_split") != "train":
        raise ValueError("Teacher-output cache generation is restricted to train.")
    if metadata.get("selected_teacher_layers") != list(TEACHER_HIDDEN_LAYERS):
        raise ValueError("Selected teacher layers differ from the approved design.")
    if metadata.get("label_to_id") != LABEL_TO_ID:
        raise ValueError("Label mapping differs from the approved project mapping.")
    if metadata.get("logits_precision") != "float32":
        raise ValueError("Teacher logits must be cached as float32.")
    if metadata.get("hidden_states_precision") != "float16":
        raise ValueError("Teacher hidden states must be cached as float16.")
    if batch_size <= 0 or shard_size <= 0:
        raise ValueError("batch_size and shard_size must be positive.")

    effective = dict(metadata)
    effective.pop("example_ids", None)
    effective.update(
        {
            "batch_size": batch_size,
            "shard_size": shard_size,
            "hidden_size": int(config.hidden_size),
            "num_labels": int(config.num_labels),
            "include_token_type_ids": include_token_type_ids,
            "hidden_state_indices": [layer + 1 for layer in TEACHER_HIDDEN_LAYERS],
            "dataset_fingerprint": dataset_fingerprint,
            "id_column": metadata.get("id_column", "id"),
            "label_column": metadata.get("label_column", "label"),
            "teacher_compute_dtype": str(next(teacher.parameters()).dtype),
        }
    )
    return effective


def _validate_payload(
    payload: Any,
    *,
    metadata: dict[str, Any],
    record: dict[str, Any],
    cache_signature: str,
) -> None:
    if not isinstance(payload, dict):
        raise TypeError(f"Cache shard {record['filename']} is not a tensor mapping.")
    expected_count = record["example_count"]
    expected_length = metadata["max_sequence_length"]
    expected_hidden_size = metadata["hidden_size"]
    expected_keys = {
        "cache_signature",
        "shard_index",
        "start_index",
        "example_count",
        "input_fingerprint",
        "example_ids",
        "labels",
        "input_ids",
        "attention_mask",
        "logits",
        "hidden_states",
    }
    if metadata["include_token_type_ids"]:
        expected_keys.add("token_type_ids")
    if set(payload) != expected_keys:
        raise ValueError(f"Cache shard {record['filename']} has unexpected fields.")
    if payload["cache_signature"] != cache_signature:
        raise ValueError(f"Cache shard {record['filename']} has a different signature.")
    for key in ("shard_index", "start_index", "example_count", "input_fingerprint"):
        if payload[key] != record[key]:
            raise ValueError(f"Cache shard {record['filename']} has invalid {key}.")
    if len(payload["example_ids"]) != expected_count:
        raise ValueError(f"Cache shard {record['filename']} has an invalid ID count.")
    if any(not isinstance(value, str) or not value for value in payload["example_ids"]):
        raise ValueError(f"Cache shard {record['filename']} contains an invalid ID.")

    expected_shapes = {
        "labels": (expected_count,),
        "input_ids": (expected_count, expected_length),
        "attention_mask": (expected_count, expected_length),
        "logits": (expected_count, 3),
        "hidden_states": (
            expected_count,
            len(TEACHER_HIDDEN_LAYERS),
            expected_length,
            expected_hidden_size,
        ),
    }
    if metadata["include_token_type_ids"]:
        expected_shapes["token_type_ids"] = (expected_count, expected_length)
    expected_dtypes = {
        "labels": torch.int64,
        "input_ids": torch.int64,
        "attention_mask": torch.int64,
        "logits": torch.float32,
        "hidden_states": torch.float16,
    }
    if metadata["include_token_type_ids"]:
        expected_dtypes["token_type_ids"] = torch.int64

    for name, shape in expected_shapes.items():
        value = payload[name]
        if not isinstance(value, torch.Tensor) or tuple(value.shape) != shape:
            raise ValueError(
                f"Cache shard {record['filename']} has invalid {name} dimensions."
            )
        if value.dtype != expected_dtypes[name]:
            raise ValueError(f"Cache shard {record['filename']} has invalid {name} dtype.")
    if not torch.all((payload["labels"] >= 0) & (payload["labels"] <= 2)).item():
        raise ValueError(f"Cache shard {record['filename']} contains invalid labels.")
    if not torch.isfinite(payload["logits"]).all().item():
        raise ValueError(f"Cache shard {record['filename']} contains non-finite logits.")
    if not torch.isfinite(payload["hidden_states"]).all().item():
        raise ValueError(
            f"Cache shard {record['filename']} contains non-finite hidden states."
        )


def _load_shard(path: Path) -> dict[str, Any]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise TypeError(f"Cache shard {path} is not a mapping.")
    return payload


def load_teacher_output_shard(path: Path) -> dict[str, Any]:
    """Load one teacher-output shard on CPU without retaining other shards."""
    return _load_shard(Path(path))


def verify_teacher_output_cache(output_dir: Path) -> dict[str, Any]:
    """Verify a completed cache, including every shard hash, shape, dtype and value."""
    output_dir = Path(output_dir)
    manifest_path = output_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Cache manifest not found: {manifest_path}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"Cache manifest is invalid JSON: {manifest_path}") from error

    if manifest.get("format_version") != CACHE_FORMAT_VERSION:
        raise ValueError("Unsupported teacher cache format version.")
    if manifest.get("status") != "complete":
        raise ValueError("Teacher cache is incomplete.")
    metadata = manifest["metadata"]
    if metadata.get("source_split") != "train":
        raise ValueError("Cache metadata does not identify the training split.")
    if metadata.get("selected_teacher_layers") != list(TEACHER_HIDDEN_LAYERS):
        raise ValueError("Cache metadata has an invalid selected-layer mapping.")
    if metadata.get("hidden_state_indices") != [
        layer + 1 for layer in TEACHER_HIDDEN_LAYERS
    ]:
        raise ValueError("Cache metadata has invalid Hugging Face hidden-state indices.")
    if metadata.get("label_to_id") != LABEL_TO_ID:
        raise ValueError("Cache metadata has an invalid label mapping.")

    expected_count = int(metadata["example_count"])
    shard_size = int(metadata["shard_size"])
    expected_shards = math.ceil(expected_count / shard_size)
    records = manifest.get("shards")
    if not isinstance(records, list) or len(records) != expected_shards:
        raise ValueError("Cache manifest does not contain the expected shard list.")

    shards_dir = output_dir / "shards"
    if not shards_dir.is_dir():
        raise FileNotFoundError(f"Cache shard directory not found: {shards_dir}")
    seen_ids: set[str] = set()
    total_examples = 0
    cache_signature = manifest["cache_signature"]
    for index, record in enumerate(records):
        start = index * shard_size
        count = min(shard_size, expected_count - start)
        expected_filename = f"shard-{index:05d}.pt"
        if (
            record.get("shard_index") != index
            or record.get("filename") != expected_filename
            or record.get("start_index") != start
            or record.get("example_count") != count
            or record.get("status") != "complete"
            or not record.get("sha256")
        ):
            raise ValueError(f"Cache manifest has an incomplete shard entry {index}.")
        path = shards_dir / expected_filename
        if not path.is_file():
            raise FileNotFoundError(f"Cache shard is missing: {path}")
        if _file_sha256(path) != record["sha256"]:
            raise ValueError(f"Cache shard checksum mismatch: {path}")
        payload = _load_shard(path)
        _validate_payload(
            payload,
            metadata=metadata,
            record=record,
            cache_signature=cache_signature,
        )
        if record["input_fingerprint"] != payload["input_fingerprint"]:
            raise ValueError(f"Cache shard source fingerprint mismatch: {path}")
        duplicates = seen_ids.intersection(payload["example_ids"])
        if duplicates:
            raise ValueError("Cache contains duplicate example IDs across shards.")
        seen_ids.update(payload["example_ids"])
        total_examples += count

    expected_files = {record["filename"] for record in records}
    actual_files = {path.name for path in shards_dir.iterdir()}
    if actual_files != expected_files:
        raise ValueError(
            "Cache shard directory contains missing or unexpected files."
        )
    if total_examples != expected_count or len(seen_ids) != expected_count:
        raise ValueError("Cache shard coverage does not match the expected example count.")
    if manifest.get("completed_example_count") != expected_count:
        raise ValueError("Cache manifest has an invalid completed example count.")
    return manifest


def generate_teacher_output_cache(
    teacher: torch.nn.Module,
    train_dataset: Any,
    output_dir: Path,
    metadata: dict[str, Any],
    *,
    batch_size: int = 8,
    shard_size: int = 64,
    id_column: str = "id",
    label_column: str = "label",
) -> dict[str, Any]:
    """Generate or resume a train-only teacher cache with atomic shard writes."""
    if batch_size <= 0 or shard_size <= 0:
        raise ValueError("batch_size and shard_size must be positive.")
    if not hasattr(train_dataset, "column_names"):
        raise TypeError("train_dataset must expose its dataset column_names.")
    columns = set(train_dataset.column_names)
    include_token_type_ids = "token_type_ids" in columns
    if not {"input_ids", "attention_mask", id_column, label_column}.issubset(columns):
        raise ValueError("Training dataset lacks required cache input columns.")
    if int(metadata.get("example_count", -1)) != len(train_dataset):
        raise ValueError("Training dataset size does not match cache metadata.")

    max_sequence_length = int(metadata["max_sequence_length"])
    records, dataset_fingerprint = _prepare_shards(
        train_dataset,
        shard_size=shard_size,
        id_column=id_column,
        label_column=label_column,
        max_sequence_length=max_sequence_length,
        include_token_type_ids=include_token_type_ids,
    )
    effective_metadata = _cache_metadata(
        teacher,
        metadata,
        batch_size=batch_size,
        shard_size=shard_size,
        include_token_type_ids=include_token_type_ids,
        dataset_fingerprint=dataset_fingerprint,
    )
    cache_signature = hashlib.sha256(_canonical_json(effective_metadata)).hexdigest()
    output_dir = Path(output_dir)
    shards_dir = output_dir / "shards"
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "manifest.json"

    manifest = {
        "format_version": CACHE_FORMAT_VERSION,
        "status": "in_progress",
        "cache_signature": cache_signature,
        "metadata": effective_metadata,
        "completed_example_count": 0,
        "shards": records,
    }
    if manifest_path.exists():
        try:
            existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            raise ValueError(f"Cache manifest is invalid JSON: {manifest_path}") from error
        if (
            existing.get("format_version") != CACHE_FORMAT_VERSION
            or existing.get("cache_signature") != cache_signature
            or existing.get("metadata") != effective_metadata
        ):
            raise FileExistsError(
                f"{output_dir} contains a cache for different inputs or settings."
            )
        if existing.get("status") not in {"in_progress", "complete"}:
            raise ValueError("Existing cache manifest has an invalid status.")
        existing_records = existing.get("shards")
        if not isinstance(existing_records, list) or len(existing_records) != len(records):
            raise ValueError("Existing cache manifest has an invalid shard layout.")
        legacy_shard_index = False
        for saved in existing_records:
            if "shard_index" not in saved and "index" in saved:
                saved["shard_index"] = saved.pop("index")
                legacy_shard_index = True
            elif "index" in saved and saved["index"] != saved["shard_index"]:
                raise ValueError("Existing cache manifest has conflicting shard indices.")
        for expected, saved in zip(records, existing_records):
            for key in (
                "shard_index",
                "filename",
                "start_index",
                "example_count",
                "input_fingerprint",
            ):
                if saved.get(key) != expected[key]:
                    raise ValueError("Existing cache manifest has a different shard layout.")
            if saved.get("status") not in {"pending", "complete"}:
                raise ValueError("Existing cache has an invalid shard status.")
        manifest = existing
        if legacy_shard_index:
            _write_json_atomic(manifest, manifest_path)
    elif any(output_dir.iterdir()):
        raise FileExistsError(
            f"{output_dir} is not empty and has no cache manifest; it was not overwritten."
        )

    shards_dir.mkdir(parents=True, exist_ok=True)
    if not manifest_path.exists():
        _write_json_atomic(manifest, manifest_path)
    expected_names = {record["filename"] for record in manifest["shards"]}
    unexpected_names = {path.name for path in shards_dir.iterdir()} - expected_names - {
        f"{name}.tmp" for name in expected_names
    }
    if unexpected_names:
        raise FileExistsError(
            f"Unexpected files in cache shard directory: {sorted(unexpected_names)}."
        )

    if manifest.get("status") == "complete":
        return verify_teacher_output_cache(output_dir)

    module_training_states = [(module, module.training) for module in teacher.modules()]
    teacher.eval()
    try:
        with torch.inference_mode():
            for index, record in enumerate(manifest["shards"]):
                shard_path = shards_dir / record["filename"]
                temporary_path = shard_path.with_name(shard_path.name + ".tmp")

                if record["status"] == "complete":
                    if not shard_path.is_file():
                        raise FileNotFoundError(
                            f"Manifested cache shard is missing: {shard_path}"
                        )
                    if _file_sha256(shard_path) != record["sha256"]:
                        raise ValueError(f"Cache shard checksum mismatch: {shard_path}")
                    payload = _load_shard(shard_path)
                    _validate_payload(
                        payload,
                        metadata=effective_metadata,
                        record=record,
                        cache_signature=cache_signature,
                    )
                    continue

                start = record["start_index"]
                stop = start + record["example_count"]
                source = _source_batch(
                    train_dataset,
                    start,
                    stop,
                    id_column=id_column,
                    label_column=label_column,
                    max_sequence_length=max_sequence_length,
                    include_token_type_ids=include_token_type_ids,
                )
                if _source_fingerprint(source) != record["input_fingerprint"]:
                    raise ValueError(
                        f"Training data changed while preparing shard {index}."
                    )

                if shard_path.exists():
                    payload = _load_shard(shard_path)
                    _validate_payload(
                        payload,
                        metadata=effective_metadata,
                        record=record,
                        cache_signature=cache_signature,
                    )
                    if payload["input_fingerprint"] != record["input_fingerprint"]:
                        raise ValueError(
                            f"Untracked shard does not match current inputs: {shard_path}"
                        )
                    record["sha256"] = _file_sha256(shard_path)
                    record["status"] = "complete"
                    manifest["completed_example_count"] = sum(
                        item["example_count"]
                        for item in manifest["shards"]
                        if item["status"] == "complete"
                    )
                    _write_json_atomic(manifest, manifest_path)
                    continue

                if temporary_path.exists():
                    temporary_path.unlink()
                logits_batches = []
                hidden_state_batches = []
                parameter = next(teacher.parameters())
                device = parameter.device
                for batch_start in range(0, record["example_count"], batch_size):
                    batch_stop = min(batch_start + batch_size, record["example_count"])
                    batch_input = {
                        "input_ids": torch.tensor(
                            source["input_ids"][batch_start:batch_stop],
                            dtype=torch.long,
                            device=device,
                        ),
                        "attention_mask": torch.tensor(
                            source["attention_mask"][batch_start:batch_stop],
                            dtype=torch.long,
                            device=device,
                        ),
                    }
                    if include_token_type_ids:
                        batch_input["token_type_ids"] = torch.tensor(
                            source["token_type_ids"][batch_start:batch_stop],
                            dtype=torch.long,
                            device=device,
                        )
                    output = teacher(
                        **batch_input,
                        output_hidden_states=True,
                        return_dict=True,
                    )
                    if output.hidden_states is None:
                        raise RuntimeError("Teacher did not return hidden states.")
                    if tuple(output.logits.shape) != (batch_stop - batch_start, 3):
                        raise ValueError("Teacher returned logits with an invalid shape.")
                    selected_hidden_states = torch.stack(
                        [
                            output.hidden_states[layer + 1]
                            for layer in TEACHER_HIDDEN_LAYERS
                        ],
                        dim=1,
                    )
                    if not torch.isfinite(output.logits).all().item():
                        raise ValueError(f"Teacher returned non-finite logits at row {start}.")
                    if not torch.isfinite(selected_hidden_states).all().item():
                        raise ValueError(
                            f"Teacher returned non-finite hidden states at row {start}."
                        )
                    logits_batches.append(
                        output.logits.detach().to(device="cpu", dtype=torch.float32)
                    )
                    hidden_state_batches.append(
                        selected_hidden_states.detach().to(
                            device="cpu",
                            dtype=torch.float16,
                        )
                    )

                payload = {
                    "cache_signature": cache_signature,
                    "shard_index": record["shard_index"],
                    "start_index": start,
                    "example_count": record["example_count"],
                    "input_fingerprint": record["input_fingerprint"],
                    "example_ids": source["example_ids"],
                    "labels": torch.tensor(source["labels"], dtype=torch.long),
                    "input_ids": torch.tensor(source["input_ids"], dtype=torch.long),
                    "attention_mask": torch.tensor(
                        source["attention_mask"],
                        dtype=torch.long,
                    ),
                    "logits": torch.cat(logits_batches, dim=0),
                    "hidden_states": torch.cat(hidden_state_batches, dim=0),
                }
                if include_token_type_ids:
                    payload["token_type_ids"] = torch.tensor(
                        source["token_type_ids"],
                        dtype=torch.long,
                    )
                _validate_payload(
                    payload,
                    metadata=effective_metadata,
                    record=record,
                    cache_signature=cache_signature,
                )
                torch.save(payload, temporary_path)
                temporary_path.replace(shard_path)
                record["sha256"] = _file_sha256(shard_path)
                record["status"] = "complete"
                manifest["completed_example_count"] = sum(
                    item["example_count"]
                    for item in manifest["shards"]
                    if item["status"] == "complete"
                )
                _write_json_atomic(manifest, manifest_path)
    finally:
        for module, was_training in module_training_states:
            module.training = was_training

    manifest["status"] = "complete"
    manifest["completed_example_count"] = len(train_dataset)
    _write_json_atomic(manifest, manifest_path)
    return verify_teacher_output_cache(output_dir)
