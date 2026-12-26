import sys
from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch

from datasets import Dataset
import torch
from transformers import BertConfig, BertForSequenceClassification


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from distillation_intent_classification.teacher_output_cache import (
    LABEL_TO_ID,
    TEACHER_HIDDEN_LAYERS,
    generate_teacher_output_cache,
    verify_teacher_output_cache,
)


def make_teacher() -> BertForSequenceClassification:
    config = BertConfig(
        vocab_size=97,
        hidden_size=24,
        num_hidden_layers=12,
        num_attention_heads=4,
        intermediate_size=48,
        max_position_embeddings=8,
        type_vocab_size=2,
        num_labels=3,
        id2label={index: label for label, index in LABEL_TO_ID.items()},
        label2id=LABEL_TO_ID,
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
    )
    return BertForSequenceClassification(config)


def make_dataset() -> Dataset:
    return Dataset.from_dict(
        {
            "id": [f"train-example-{index}" for index in range(5)],
            "label": [0, 1, 2, 0, 1],
            "input_ids": [
                [1, 5, 6, 2, 0, 0, 0, 0],
                [1, 7, 8, 9, 2, 0, 0, 0],
                [1, 10, 11, 12, 13, 2, 0, 0],
                [1, 14, 15, 2, 0, 0, 0, 0],
                [1, 16, 17, 18, 2, 0, 0, 0],
            ],
            "attention_mask": [
                [1, 1, 1, 1, 0, 0, 0, 0],
                [1, 1, 1, 1, 1, 0, 0, 0],
                [1, 1, 1, 1, 1, 1, 0, 0],
                [1, 1, 1, 1, 0, 0, 0, 0],
                [1, 1, 1, 1, 1, 0, 0, 0],
            ],
            "token_type_ids": [[0] * 8 for _ in range(5)],
        }
    )


def make_metadata() -> dict:
    return {
        "source_split": "train",
        "example_count": 5,
        "teacher_checkpoint": "fixture",
        "teacher_checkpoint_sha256": "fixture-sha256",
        "model_repository": "fixture",
        "model_revision": "fixture",
        "tokenizer_repository": "fixture",
        "tokenizer_revision": "fixture",
        "dataset_repository": "fixture",
        "dataset_configuration": "fixture",
        "dataset_revision": "fixture",
        "selected_teacher_layers": list(TEACHER_HIDDEN_LAYERS),
        "max_sequence_length": 8,
        "logits_precision": "float32",
        "hidden_states_precision": "float16",
        "seed": 42,
        "label_to_id": LABEL_TO_ID,
    }


class TeacherOutputCacheTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(29)
        self.teacher = make_teacher()
        self.dataset = make_dataset()
        self.metadata = make_metadata()
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.cache_dir = Path(self.temporary_directory.name) / "teacher-cache"

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def generate(self) -> dict:
        return generate_teacher_output_cache(
            self.teacher,
            self.dataset,
            self.cache_dir,
            self.metadata,
            batch_size=2,
            shard_size=2,
        )

    def test_cache_shards_preserve_inputs_and_verify_outputs(self) -> None:
        original_training_state = self.teacher.training
        original_weights = {
            name: value.detach().clone()
            for name, value in self.teacher.state_dict().items()
        }

        manifest = self.generate()
        verified = verify_teacher_output_cache(self.cache_dir)

        self.assertEqual(verified["status"], "complete")
        self.assertEqual(verified["completed_example_count"], 5)
        self.assertEqual(len(manifest["shards"]), 3)
        cache_metadata = manifest["metadata"]
        self.assertEqual(cache_metadata["source_split"], "train")
        self.assertEqual(cache_metadata["model_revision"], "fixture")
        self.assertEqual(cache_metadata["tokenizer_revision"], "fixture")
        self.assertEqual(cache_metadata["dataset_revision"], "fixture")
        self.assertEqual(cache_metadata["selected_teacher_layers"], [0, 2, 4, 7, 9, 11])
        self.assertEqual(cache_metadata["hidden_state_indices"], [1, 3, 5, 8, 10, 12])
        self.assertEqual(cache_metadata["max_sequence_length"], 8)
        self.assertEqual(cache_metadata["logits_precision"], "float32")
        self.assertEqual(cache_metadata["hidden_states_precision"], "float16")
        self.assertEqual(cache_metadata["example_count"], 5)
        self.assertEqual(cache_metadata["seed"], 42)
        self.assertEqual(cache_metadata["label_to_id"], LABEL_TO_ID)

        cached_ids = []
        cached_labels = []
        for shard in manifest["shards"]:
            payload = torch.load(
                self.cache_dir / "shards" / shard["filename"],
                map_location="cpu",
                weights_only=True,
            )
            self.assertEqual(shard["shard_index"], payload["shard_index"])
            start = shard["start_index"]
            stop = start + shard["example_count"]
            cached_ids.extend(payload["example_ids"])
            cached_labels.extend(payload["labels"].tolist())
            self.assertTrue(
                torch.equal(
                    payload["input_ids"],
                    torch.tensor(self.dataset["input_ids"][start:stop]),
                )
            )
            self.assertTrue(
                torch.equal(
                    payload["attention_mask"],
                    torch.tensor(self.dataset["attention_mask"][start:stop]),
                )
            )
            self.assertTrue(
                torch.equal(
                    payload["token_type_ids"],
                    torch.tensor(self.dataset["token_type_ids"][start:stop]),
                )
            )
            self.assertEqual(payload["input_ids"].dtype, torch.int64)
            self.assertEqual(payload["attention_mask"].dtype, torch.int64)
            self.assertEqual(payload["token_type_ids"].dtype, torch.int64)
            self.assertEqual(payload["logits"].dtype, torch.float32)
            self.assertEqual(payload["hidden_states"].dtype, torch.float16)
            self.assertEqual(tuple(payload["logits"].shape), (shard["example_count"], 3))
            self.assertEqual(
                tuple(payload["hidden_states"].shape),
                (shard["example_count"], 6, 8, 24),
            )
            self.assertTrue(torch.isfinite(payload["logits"]).all())
            self.assertTrue(torch.isfinite(payload["hidden_states"]).all())
        self.assertEqual(cached_ids, self.dataset["id"])
        self.assertEqual(cached_labels, self.dataset["label"])
        self.assertEqual(cached_labels, [0, 1, 2, 0, 1])
        self.assertEqual(self.teacher.training, original_training_state)
        for name, value in self.teacher.state_dict().items():
            self.assertTrue(torch.equal(value, original_weights[name]))

    def test_interrupted_generation_resumes_complete_shards(self) -> None:
        original_save = torch.save
        save_count = 0

        def fail_on_second_shard(*args, **kwargs):
            nonlocal save_count
            save_count += 1
            if save_count == 2:
                raise OSError("simulated interrupted shard write")
            return original_save(*args, **kwargs)

        with patch(
            "distillation_intent_classification.teacher_output_cache.torch.save",
            side_effect=fail_on_second_shard,
        ):
            with self.assertRaisesRegex(OSError, "simulated interrupted"):
                self.generate()

        manifest_path = self.cache_dir / "manifest.json"
        interrupted_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for shard in interrupted_manifest["shards"]:
            shard["index"] = shard.pop("shard_index")
        manifest_path.write_text(json.dumps(interrupted_manifest), encoding="utf-8")

        resumed = self.generate()
        self.assertEqual(resumed["status"], "complete")
        self.assertEqual(resumed["completed_example_count"], 5)
        self.assertEqual(len(resumed["shards"]), 3)

    def test_generation_is_deterministic(self) -> None:
        first_manifest = self.generate()
        second_dir = self.cache_dir.parent / "second-cache"
        second_manifest = generate_teacher_output_cache(
            self.teacher,
            self.dataset,
            second_dir,
            self.metadata,
            batch_size=2,
            shard_size=2,
        )

        for first, second in zip(first_manifest["shards"], second_manifest["shards"]):
            first_payload = torch.load(
                self.cache_dir / "shards" / first["filename"],
                map_location="cpu",
                weights_only=True,
            )
            second_payload = torch.load(
                second_dir / "shards" / second["filename"],
                map_location="cpu",
                weights_only=True,
            )
            self.assertEqual(first_payload["example_ids"], second_payload["example_ids"])
            self.assertTrue(torch.equal(first_payload["logits"], second_payload["logits"]))
            self.assertTrue(
                torch.equal(first_payload["hidden_states"], second_payload["hidden_states"])
            )

    def test_verification_rejects_a_missing_shard(self) -> None:
        manifest = self.generate()
        missing_path = self.cache_dir / "shards" / manifest["shards"][1]["filename"]
        missing_path.unlink()

        with self.assertRaisesRegex(FileNotFoundError, "Cache shard is missing"):
            verify_teacher_output_cache(self.cache_dir)


if __name__ == "__main__":
    unittest.main()
