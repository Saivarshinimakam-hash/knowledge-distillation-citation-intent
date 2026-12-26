import json
from pathlib import Path
import sys
import tempfile
import unittest

from datasets import ClassLabel, Dataset, DatasetDict, Features, Value
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from distillation_intent_classification.cpu_demo import (
    load_cpu_demo_checkpoint,
    predict_cpu_demo,
    run_cpu_distillation_demo,
)


LABEL_FEATURE = ClassLabel(names=["method", "background", "result"])
FEATURES = Features(
    {
        "string": Value("string"),
        "label": LABEL_FEATURE,
    }
)


def make_split(prefix: str, count: int) -> Dataset:
    phrase_by_class = {
        0: "we employ a neural network method to classify these examples",
        1: "prior research provides background for this scientific study",
        2: "our results outperform the previous comparison baseline",
    }
    labels = [index % 3 for index in range(count)]
    return Dataset.from_dict(
        {
            "string": [
                f"{phrase_by_class[label]} {prefix} record {index}"
                for index, label in enumerate(labels)
            ],
            "label": labels,
        },
        features=FEATURES,
    )


def make_dataset() -> DatasetDict:
    return DatasetDict(
        {
            "train": make_split("train", 30),
            "validation": make_split("validation", 9),
            "test": make_split("test", 9),
        }
    )


class CpuDemoTests(unittest.TestCase):
    def test_end_to_end_training_saves_reloadable_distilled_student(self) -> None:
        dataset = make_dataset()
        with tempfile.TemporaryDirectory() as temporary:
            output_dir = Path(temporary) / "cpu_demo"
            result = run_cpu_distillation_demo(
                dataset,
                output_dir,
                seed=23,
                epochs=1,
                batch_size=9,
            )

            self.assertEqual(result["status"], "completed")
            self.assertEqual(result["mode"], "cpu_demo")
            self.assertFalse(result["is_scibert_research"])
            self.assertEqual(result["teacher_targets"]["source_split"], "train")
            self.assertEqual(
                result["teacher_targets"]["example_count"],
                len(dataset["train"]),
            )
            self.assertEqual(
                result["split_sizes"],
                {"train": 30, "validation": 9, "test": 9},
            )
            self.assertGreater(result["teacher"]["parameter_count"], result["student"]["parameter_count"])
            self.assertTrue((output_dir / "metrics.csv").is_file())
            self.assertTrue((output_dir / "history.json").is_file())
            self.assertTrue((output_dir / "teacher_train_logits.pt").is_file())
            self.assertTrue((output_dir / "teacher" / "model.pt").is_file())
            self.assertTrue((output_dir / "student" / "model.pt").is_file())

            targets = torch.load(
                output_dir / "teacher_train_logits.pt",
                map_location="cpu",
                weights_only=True,
            )
            self.assertEqual(targets["source_split"], "train")
            self.assertEqual(tuple(targets["logits"].shape), (30, 3))

            reloaded_model, model_config = load_cpu_demo_checkpoint(
                output_dir / "student" / "model.pt"
            )
            prediction = predict_cpu_demo(
                reloaded_model,
                model_config,
                "we compare our method with prior results",
            )
            self.assertIn(
                prediction["predicted_label"],
                {"Method", "Background", "Result comparison"},
            )
            self.assertEqual(prediction["model"], "CPU demonstration student")
            self.assertEqual(set(prediction["probabilities"]), {
                "Method",
                "Background",
                "Result comparison",
            })
            self.assertAlmostEqual(sum(prediction["probabilities"].values()), 1.0, places=6)

            teacher_model, teacher_config = load_cpu_demo_checkpoint(
                output_dir / "teacher" / "model.pt",
                expected_role=None,
            )
            teacher_prediction = predict_cpu_demo(
                teacher_model,
                teacher_config,
                "prior research provides background for this scientific study",
            )
            self.assertEqual(teacher_prediction["model"], "CPU demonstration teacher")
            self.assertEqual(
                set(teacher_prediction["probabilities"]),
                {"Method", "Background", "Result comparison"},
            )

            saved_result = json.loads(
                (output_dir / "results.json").read_text(encoding="utf-8")
            )
            self.assertEqual(saved_result["status"], "completed")
            self.assertEqual(saved_result["student"]["best_epoch"], 1)

    def test_rejects_empty_split_and_invalid_labels(self) -> None:
        dataset = make_dataset()
        invalid_train = Dataset.from_dict(
            {
                "string": ["an invalid label example"],
                "label": [4],
            },
            features=Features(
                {
                    "string": Value("string"),
                    "label": Value("int64"),
                }
            ),
        )
        invalid = DatasetDict(
            {
                "train": invalid_train,
                "validation": dataset["validation"],
                "test": dataset["test"],
            }
        )
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(ValueError, "labels must be"):
                run_cpu_distillation_demo(
                    invalid,
                    Path(temporary) / "bad",
                    epochs=1,
                    batch_size=3,
                )
            empty_validation = Dataset.from_dict(
                {"string": [], "label": []},
                features=FEATURES,
            )
            empty = DatasetDict(
                {
                    "train": dataset["train"],
                    "validation": empty_validation,
                    "test": dataset["test"],
                }
            )
            with self.assertRaisesRegex(ValueError, "split is empty"):
                run_cpu_distillation_demo(
                    empty,
                    Path(temporary) / "empty",
                    epochs=1,
                    batch_size=3,
                )


if __name__ == "__main__":
    unittest.main()
