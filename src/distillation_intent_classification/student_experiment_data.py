"""Train-only teacher-cache access and verified whitespace augmentation."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

from .teacher_output_cache import (
    TEACHER_HIDDEN_LAYERS,
    load_teacher_output_shard,
    verify_teacher_output_cache,
)


class CachedTrainingDataset(Dataset):
    """Align the verified, train-only cache with processed training examples."""

    def __init__(
        self,
        dataset: Any,
        cache_dir: Path,
        *,
        id_column: str = "id",
        label_column: str = "label",
        include_features: bool,
        expected_teacher_checkpoint_sha256: str | None = None,
        expected_teacher_revision: str | None = None,
    ) -> None:
        self.dataset = dataset
        self.cache_dir = Path(cache_dir)
        self.manifest = verify_teacher_output_cache(self.cache_dir)
        metadata = self.manifest["metadata"]
        if metadata["source_split"] != "train":
            raise ValueError("Student training targets must come from the train cache.")
        if (
            expected_teacher_checkpoint_sha256 is not None
            and metadata.get("teacher_checkpoint_sha256")
            != expected_teacher_checkpoint_sha256
        ):
            raise ValueError(
                "Teacher cache was generated from a different checkpoint."
            )
        if (
            expected_teacher_revision is not None
            and metadata.get("model_revision") != expected_teacher_revision
        ):
            raise ValueError("Teacher cache uses a different model revision.")
        if len(dataset) != metadata["example_count"]:
            raise ValueError("Teacher cache and processed training split sizes differ.")
        self.records = self.manifest["shards"]
        self.shard_size = int(metadata["shard_size"])
        self.id_column = id_column
        self.label_column = label_column
        self.include_features = include_features
        self._loaded_shard_index: int | None = None
        self._loaded_shard: dict[str, Any] | None = None
        self._feature_slots = {
            layer: TEACHER_HIDDEN_LAYERS.index(layer)
            for layer in TEACHER_HIDDEN_LAYERS
        }

        for record in self.records:
            payload = load_teacher_output_shard(
                self.cache_dir / "shards" / record["filename"]
            )
            start = record["start_index"]
            stop = start + record["example_count"]
            source = dataset[start:stop]
            if list(source[id_column]) != payload["example_ids"]:
                raise ValueError("Teacher cache example IDs do not match training data.")
            if [int(value) for value in source[label_column]] != payload["labels"].tolist():
                raise ValueError("Teacher cache labels do not match training data.")
            for field in ("input_ids", "attention_mask", "token_type_ids"):
                if field in payload and field in source:
                    expected = torch.as_tensor(source[field], dtype=torch.int64)
                    if not torch.equal(payload[field], expected):
                        raise ValueError(
                            f"Teacher cache {field} does not match training data."
                        )

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        if index < 0 or index >= len(self):
            raise IndexError(index)
        shard_index = index // self.shard_size
        if shard_index != self._loaded_shard_index:
            record = self.records[shard_index]
            self._loaded_shard = load_teacher_output_shard(
                self.cache_dir / "shards" / record["filename"]
            )
            self._loaded_shard_index = shard_index
        if self._loaded_shard is None:
            raise RuntimeError("Teacher cache shard failed to load.")
        offset = index - self.records[shard_index]["start_index"]
        payload = self._loaded_shard
        item = {
            "input_ids": payload["input_ids"][offset],
            "attention_mask": payload["attention_mask"][offset],
            "labels": payload["labels"][offset],
            "teacher_logits": payload["logits"][offset],
        }
        if "token_type_ids" in payload:
            item["token_type_ids"] = payload["token_type_ids"][offset]
        if self.include_features:
            item["teacher_hidden_states"] = payload["hidden_states"][offset]
        return item

    def teacher_feature_slot(self, teacher_layer: int) -> int:
        try:
            return self._feature_slots[teacher_layer]
        except KeyError as error:
            raise ValueError(
                f"Teacher layer {teacher_layer} is not present in the cache."
            ) from error


class TokenizedSplitDataset(Dataset):
    """Expose just the model input and label columns from a saved split."""

    def __init__(self, dataset: Any, label_column: str = "label") -> None:
        self.dataset = dataset
        self.label_column = label_column

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        row = self.dataset[index]
        item = {
            "input_ids": torch.as_tensor(row["input_ids"], dtype=torch.int64),
            "attention_mask": torch.as_tensor(row["attention_mask"], dtype=torch.int64),
            "labels": torch.tensor(int(row[self.label_column]), dtype=torch.int64),
        }
        if "token_type_ids" in row:
            item["token_type_ids"] = torch.as_tensor(
                row["token_type_ids"], dtype=torch.int64
            )
        return item


class ExpandedCachedDataset(Dataset):
    """Present validated augmented variants as extra train-only cache rows."""

    def __init__(
        self,
        dataset: CachedTrainingDataset,
        source_indices: list[int],
    ) -> None:
        self.dataset = dataset
        self.source_indices = source_indices

    def __len__(self) -> int:
        return len(self.source_indices)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return self.dataset[self.source_indices[index]]


class ShardBatchSampler:
    """Shuffle shards and their examples while retaining cache locality."""

    def __init__(
        self,
        dataset_size: int,
        shard_size: int,
        batch_size: int,
        seed: int,
        groups: list[list[int]] | None = None,
    ):
        if min(dataset_size, shard_size, batch_size) <= 0:
            raise ValueError("Dataset, shard and batch sizes must be positive.")
        self.dataset_size = dataset_size
        self.shard_size = shard_size
        self.batch_size = batch_size
        self.seed = seed
        self.epoch = 0
        self.groups = groups

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        if self.groups is not None:
            return sum(
                (len(group) + self.batch_size - 1) // self.batch_size
                for group in self.groups
            )
        return sum(
            (min(self.shard_size, self.dataset_size - start) + self.batch_size - 1)
            // self.batch_size
            for start in range(0, self.dataset_size, self.shard_size)
        )

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        if self.groups is None:
            groups = []
            for start in range(0, self.dataset_size, self.shard_size):
                groups.append(list(range(start, min(start + self.shard_size, self.dataset_size))))
        else:
            groups = self.groups
        for shard in torch.randperm(len(groups), generator=generator).tolist():
            group = groups[shard]
            order = torch.randperm(len(group), generator=generator).tolist()
            for offset in range(0, len(order), self.batch_size):
                yield [group[index] for index in order[offset : offset + self.batch_size]]


def prepare_whitespace_augmentation(
    dataset: Any,
    tokenizer: Any,
    *,
    probability: float,
    seed: int,
    max_length: int,
    text_column: str = "string",
    id_column: str = "id",
) -> list[dict[str, str]]:
    """Validate tokenizer-invariant outer whitespace changes on training rows only."""
    if not 0.0 <= probability <= 1.0:
        raise ValueError("augmentation probability must be between zero and one.")
    rng = random.Random(seed)
    records: list[dict[str, str]] = []
    for row in dataset:
        if rng.random() >= probability:
            continue
        text = row.get(text_column)
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Augmentation requires non-empty training text.")
        augmented = f"  {text}  "
        encoded = tokenizer(
            augmented,
            padding="max_length",
            truncation=True,
            max_length=max_length,
        )
        for field in ("input_ids", "attention_mask", "token_type_ids"):
            if field in row and field in encoded:
                if list(encoded[field]) != list(row[field]):
                    raise ValueError(
                        "Whitespace augmentation changed tokenization; refusing "
                        "to reuse the original label or teacher target."
                    )
        records.append(
            {
                "example_id": str(row[id_column]),
                "transformation": "surrounding_whitespace",
            }
        )
    return records
