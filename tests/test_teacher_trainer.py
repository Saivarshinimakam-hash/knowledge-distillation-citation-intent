import sys
from pathlib import Path
import unittest

from datasets import ClassLabel, Dataset, DatasetDict, Features, Sequence, Value
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from distillation_intent_classification.teacher_trainer import (
    collate_classification_batch,
    compute_classification_metrics,
    linear_warmup_decay_factor,
    should_select_checkpoint,
    validate_processed_dataset,
)


class TeacherTrainerTests(unittest.TestCase):
    def test_metrics_include_all_project_classes_and_confusion_matrix(self) -> None:
        id_to_label = {
            0: "Method",
            1: "Background",
            2: "Result comparison",
        }
        metrics = compute_classification_metrics(
            references=[0, 0, 1, 1, 2, 2],
            predictions=[0, 1, 1, 2, 2, 0],
            id_to_label=id_to_label,
        )

        self.assertEqual(metrics["accuracy"], 0.5)
        self.assertEqual(metrics["macro_f1"], 0.5)
        self.assertEqual(
            metrics["confusion_matrix"],
            [[1, 1, 0], [0, 1, 1], [1, 0, 1]],
        )
        self.assertIn("Result comparison", metrics["classification_report"])
        self.assertEqual(
            metrics["per_class"]["Result comparison"]["support"],
            2,
        )

    def test_metrics_handle_a_class_with_no_predictions(self) -> None:
        metrics = compute_classification_metrics(
            references=[0, 1, 2],
            predictions=[0, 0, 0],
            id_to_label={0: "Method", 1: "Background", 2: "Result comparison"},
        )

        self.assertEqual(metrics["per_class"]["Background"]["precision"], 0.0)
        self.assertEqual(metrics["per_class"]["Background"]["recall"], 0.0)
        self.assertEqual(metrics["per_class"]["Result comparison"]["f1"], 0.0)

    def test_collator_only_returns_model_inputs_and_labels(self) -> None:
        batch = collate_classification_batch(
            [
                {
                    "input_ids": [1, 2],
                    "attention_mask": [1, 1],
                    "token_type_ids": [0, 0],
                    "label": 0,
                    "string": "text one",
                },
                {
                    "input_ids": [3, 4],
                    "attention_mask": [1, 1],
                    "token_type_ids": [0, 0],
                    "label": 2,
                    "string": "text two",
                },
            ]
        )

        self.assertEqual(set(batch), {
            "input_ids",
            "attention_mask",
            "token_type_ids",
            "labels",
        })
        self.assertEqual(tuple(batch["input_ids"].shape), (2, 2))
        self.assertTrue(torch.equal(batch["labels"], torch.tensor([0, 2])))

    def test_scheduler_warms_up_then_decays(self) -> None:
        self.assertAlmostEqual(linear_warmup_decay_factor(0, 2, 6), 0.5)
        self.assertEqual(linear_warmup_decay_factor(2, 2, 6), 1.0)
        self.assertEqual(linear_warmup_decay_factor(6, 2, 6), 0.0)

    def test_checkpoint_selection_uses_unrounded_macro_f1(self) -> None:
        earlier_score = 0.50000041
        later_score = 0.50000049

        self.assertEqual(round(earlier_score, 6), round(later_score, 6))
        self.assertTrue(should_select_checkpoint(later_score, earlier_score))
        self.assertFalse(should_select_checkpoint(earlier_score, later_score))

    def test_processed_dataset_validation_rejects_wrong_label_mapping(self) -> None:
        features = Features(
            {
                "string": Value("string"),
                "label": ClassLabel(names=["method", "background", "result"]),
                "input_ids": Sequence(Value("int32")),
                "attention_mask": Sequence(Value("int8")),
            }
        )
        split = Dataset.from_dict(
            {
                "string": ["example"],
                "label": [0],
                "input_ids": [[1, 2]],
                "attention_mask": [[1, 1]],
            },
            features=features,
        )
        dataset = DatasetDict(
            {
                "train": split,
                "validation": split,
                "test": split,
            }
        )
        data_config = {
            "dataset": {
                "expected_splits": ["train", "validation", "test"],
            },
            "text_column": "string",
            "label_column": "label",
            "max_sequence_length": 2,
        }
        teacher_config = {
            "classes": [
                {"id": 0, "dataset_label": "background", "display_name": "Background"},
                {"id": 1, "dataset_label": "method", "display_name": "Method"},
                {
                    "id": 2,
                    "dataset_label": "result",
                    "display_name": "Result comparison",
                },
            ],
            "expected_split_sizes": {
                "train": 1,
                "validation": 1,
                "test": 1,
            },
        }

        with self.assertRaisesRegex(ValueError, "does not match"):
            validate_processed_dataset(dataset, data_config, teacher_config)


if __name__ == "__main__":
    unittest.main()
