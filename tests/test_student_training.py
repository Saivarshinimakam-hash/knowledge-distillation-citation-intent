import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from datasets import Dataset
import torch
from transformers import BertConfig, BertForSequenceClassification


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from distillation_intent_classification.student_experiment_data import (
    CachedTrainingDataset,
)
from distillation_intent_classification.student_evaluation import classification_metrics
from distillation_intent_classification.student_experiment_runner import (
    archive_experiment_output,
    configured_experiments,
    is_valid_completed_result,
    read_experiment_config,
)
from distillation_intent_classification.student_model import (
    STUDENT_LAYER_MAPPINGS,
    build_student_model,
)
from distillation_intent_classification.student_training import (
    compute_training_loss,
    run_training_experiment,
)
from distillation_intent_classification.teacher_output_cache import (
    LABEL_TO_ID,
    TEACHER_HIDDEN_LAYERS,
    generate_teacher_output_cache,
)


MAX_LENGTH = 8
CLASS_NAMES = ["Method", "Background", "Result comparison"]


def make_teacher() -> BertForSequenceClassification:
    config = BertConfig(
        vocab_size=97,
        hidden_size=24,
        num_hidden_layers=12,
        num_attention_heads=4,
        intermediate_size=48,
        max_position_embeddings=128,
        type_vocab_size=2,
        num_labels=3,
        id2label={index: label for label, index in LABEL_TO_ID.items()},
        label2id=LABEL_TO_ID,
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
    )
    return BertForSequenceClassification(config)


def make_dataset(prefix: str, count: int = 4) -> Dataset:
    input_ids = [
        [1, 5 + index, 10 + index, 2, 0, 0, 0, 0]
        for index in range(count)
    ]
    attention_masks = [[1, 1, 1, 1, 0, 0, 0, 0] for _ in range(count)]
    return Dataset.from_dict(
        {
            "id": [f"{prefix}-{index}" for index in range(count)],
            "string": [f"citation text {prefix} {index}" for index in range(count)],
            "label": [index % 3 for index in range(count)],
            "input_ids": input_ids,
            "attention_mask": attention_masks,
            "token_type_ids": [[0] * MAX_LENGTH for _ in range(count)],
        }
    )


class FixtureTokenizer:
    def __init__(self, dataset: Dataset) -> None:
        self.encoded = {
            text.strip(): {
                field: row[field]
                for field in ("input_ids", "attention_mask", "token_type_ids")
            }
            for text, row in zip(dataset["string"], dataset)
        }

    def __call__(self, text, *, padding, truncation, max_length):
        return self.encoded[text.strip()]

    def save_pretrained(self, path: Path) -> None:
        (Path(path) / "tokenizer_config.json").write_text(
            json.dumps({"fixture": True}),
            encoding="utf-8",
        )


def cache_metadata(count: int) -> dict:
    return {
        "source_split": "train",
        "example_count": count,
        "teacher_checkpoint": "synthetic-teacher",
        "teacher_checkpoint_sha256": "synthetic-sha256",
        "model_revision": "synthetic",
        "tokenizer_revision": "synthetic",
        "dataset_revision": "synthetic",
        "selected_teacher_layers": list(TEACHER_HIDDEN_LAYERS),
        "max_sequence_length": MAX_LENGTH,
        "logits_precision": "float32",
        "hidden_states_precision": "float16",
        "seed": 42,
        "label_to_id": LABEL_TO_ID,
        "id_column": "id",
        "label_column": "label",
    }


DEFAULT_TRAINING = {
    "seed": 42,
    "epochs": 1,
    "batch_size": 2,
    "evaluation_batch_size": 2,
    "learning_rate": 0.0001,
    "weight_decay": 0.0,
    "gradient_accumulation_steps": 2,
    "warmup_ratio": 0.0,
    "max_gradient_norm": 1.0,
    "temperature": 3.0,
    "kd_alpha": 0.7,
    "feature_beta": 0.5,
    "augmentation_probability": 1.0,
    "mixed_precision": True,
}


class StudentTrainingTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(31)
        self.teacher = make_teacher()
        self.train = make_dataset("train")
        self.validation = make_dataset("validation", 3)
        self.test = make_dataset("test", 3)
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        self.cache_dir = self.root / "train-cache"
        generate_teacher_output_cache(
            self.teacher,
            self.train,
            self.cache_dir,
            cache_metadata(len(self.train)),
            batch_size=2,
            shard_size=2,
        )

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def test_feature_loss_masks_padding_positions(self) -> None:
        logits = torch.zeros((1, 3), requires_grad=True)
        batch = {
            "labels": torch.tensor([0]),
            "attention_mask": torch.tensor([[1, 1, 0]]),
            "teacher_hidden_states": torch.tensor(
                [[[[1.0, 2.0], [3.0, 4.0], [10.0, 20.0]],
                  [[2.0, 3.0], [4.0, 5.0], [30.0, 40.0]]]]
            ),
        }
        student_hidden = (
            torch.zeros((1, 3, 2)),
            torch.zeros((1, 3, 2)),
            torch.zeros((1, 3, 2)),
        )
        loss = compute_training_loss(
            logits,
            batch,
            "Feature KD",
            student_hidden_states=student_hidden,
            student_layer_mapping=(0, 11),
            teacher_feature_slots={0: 0, 11: 1},
        )
        changed_padding = dict(batch)
        changed_padding["teacher_hidden_states"] = batch[
            "teacher_hidden_states"
        ].clone()
        changed_padding["teacher_hidden_states"][:, :, 2] = 100000.0
        changed_loss = compute_training_loss(
            logits,
            changed_padding,
            "Feature KD",
            student_hidden_states=student_hidden,
            student_layer_mapping=(0, 11),
            teacher_feature_slots={0: 0, 11: 1},
        )
        torch.testing.assert_close(loss, changed_loss)

    def test_soft_kd_and_ce_losses_are_finite(self) -> None:
        logits = torch.tensor([[2.0, 0.0, -1.0]], requires_grad=True)
        batch = {
            "labels": torch.tensor([0]),
            "teacher_logits": torch.tensor([[0.0, 2.0, -1.0]]),
        }
        ce = compute_training_loss(logits, batch, "CE")
        soft_kd = compute_training_loss(logits, batch, "Soft KD")
        augmentation_kd = compute_training_loss(logits, batch, "Augmentation KD")
        self.assertTrue(torch.isfinite(ce))
        self.assertTrue(torch.isfinite(soft_kd))
        self.assertTrue(torch.isfinite(augmentation_kd))
        self.assertNotEqual(float(ce.detach()), float(soft_kd.detach()))

    def test_all_methods_and_student_sizes_save_complete_outputs(self) -> None:
        cases = [
            ("S2", "CE"),
            ("S2", "Soft KD"),
            ("S2", "Feature KD"),
            ("S2", "Augmentation KD"),
            ("S4", "CE"),
            ("S6", "CE"),
        ]
        for student_name, method in cases:
            with self.subTest(student=student_name, method=method):
                experiment_id = (
                    f"{student_name.lower()}-{method.lower().replace(' ', '-')}"
                )
                experiment = {
                    "experiment_id": experiment_id,
                    "student": student_name,
                    "method": method,
                }
                result = run_training_experiment(
                    build_student_model(self.teacher, student_name),
                    self.train,
                    self.validation,
                    self.test,
                    experiment=experiment,
                    training_config=dict(DEFAULT_TRAINING),
                    output_dir=self.root / experiment_id,
                    device=torch.device("cpu"),
                    cache_dir=(
                        self.cache_dir
                        if method != "CE"
                        else None
                    ),
                    tokenizer=FixtureTokenizer(self.train),
                    class_names=CLASS_NAMES,
                )
                result_path = self.root / experiment_id / "result.json"
                saved = json.loads(result_path.read_text(encoding="utf-8"))
                self.assertEqual(saved["status"], "completed")
                self.assertEqual(saved["seed"], 42)
                self.assertEqual(saved["best_epoch"], 1)
                self.assertEqual(saved["parameter_count"], result["parameter_count"])
                self.assertGreater(saved["checkpoint_size_bytes"], 0)
                self.assertEqual(len(saved["test_metrics"]["confusion_matrix"]), 3)
                self.assertEqual(
                    set(saved["test_metrics"]["per_class"]),
                    set(CLASS_NAMES),
                )
                self.assertTrue(
                    is_valid_completed_result(result_path, experiment_id)
                )
                if method == "Augmentation KD":
                    self.assertEqual(
                        saved["augmentation"]["selected_training_examples"],
                        len(self.train),
                    )

    def test_epoch_checkpoint_resumes_and_completed_results_are_detectable(self) -> None:
        experiment_id = "s2-ce"
        experiment = {
            "experiment_id": experiment_id,
            "student": "S2",
            "method": "CE",
        }
        output_dir = self.root / experiment_id
        training_config = dict(DEFAULT_TRAINING)
        training_config["epochs"] = 2
        kwargs = {
            "train_split": self.train,
            "validation_split": self.validation,
            "test_split": self.test,
            "experiment": experiment,
            "training_config": training_config,
            "output_dir": output_dir,
            "device": torch.device("cpu"),
            "class_names": CLASS_NAMES,
            "tokenizer": FixtureTokenizer(self.train),
        }
        from distillation_intent_classification.student_evaluation import evaluate_model

        validation_calls = 0

        def interrupt_during_second_epoch(*args, **call_kwargs):
            nonlocal validation_calls
            validation_calls += 1
            if validation_calls == 2:
                raise OSError("simulated interruption")
            return evaluate_model(*args, **call_kwargs)

        with patch(
            "distillation_intent_classification.student_training.evaluate_model",
            side_effect=interrupt_during_second_epoch,
        ):
            with self.assertRaisesRegex(OSError, "simulated interruption"):
                run_training_experiment(
                    build_student_model(self.teacher, "S2"),
                    **kwargs,
                )
        interrupted_history = json.loads(
            (output_dir / "history.json").read_text(encoding="utf-8")
        )
        self.assertEqual(interrupted_history["status"], "in_progress")
        self.assertEqual(len(interrupted_history["history"]), 1)

        result_path = output_dir / "result.json"
        self.assertFalse(result_path.exists())
        resumed = run_training_experiment(
            build_student_model(self.teacher, "S2"),
            **kwargs,
        )
        self.assertIn(resumed["best_epoch"], (1, 2))
        self.assertTrue(is_valid_completed_result(result_path, experiment_id))
        archived = archive_experiment_output(output_dir)
        self.assertIsNotNone(archived)
        self.assertTrue((archived / "result.json").is_file())
        self.assertFalse(output_dir.exists())

    def test_matrix_has_all_twelve_configurations(self) -> None:
        config = read_experiment_config(PROJECT_ROOT / "configs" / "student_experiments.json")
        experiments = configured_experiments(config)
        self.assertEqual(len(experiments), 12)
        self.assertEqual(
            {experiment["student"] for experiment in experiments},
            set(STUDENT_LAYER_MAPPINGS),
        )
        self.assertEqual(
            {
                experiment["method"]
                for experiment in experiments
            },
            {"CE", "Soft KD", "Feature KD", "Augmentation KD"},
        )

    def test_metric_shapes_and_values(self) -> None:
        metrics = classification_metrics(
            [0, 1, 2, 2],
            [0, 2, 2, 1],
            CLASS_NAMES,
        )
        self.assertEqual(metrics["confusion_matrix"], [[1, 0, 0], [0, 0, 1], [0, 1, 1]])
        self.assertEqual(metrics["accuracy"], 0.5)
        self.assertAlmostEqual(metrics["macro_f1"], (1 + 0 + 0.5) / 3)

    def test_cached_dataset_rejects_misaligned_labels(self) -> None:
        original = self.train
        mismatched = original.map(
            lambda row: {"label": (row["label"] + 1) % 3}
        )
        with self.assertRaisesRegex(ValueError, "labels do not match"):
            CachedTrainingDataset(
                mismatched,
                self.cache_dir,
                include_features=False,
            )

    def test_cached_dataset_rejects_different_teacher_checkpoint(self) -> None:
        with self.assertRaisesRegex(ValueError, "different checkpoint"):
            CachedTrainingDataset(
                self.train,
                self.cache_dir,
                include_features=False,
                expected_teacher_checkpoint_sha256="wrong-checkpoint",
            )


if __name__ == "__main__":
    unittest.main()
