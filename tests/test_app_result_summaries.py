import csv
import json
from pathlib import Path
import tempfile
import unittest

from app import load_cpu_demo_results, load_student_result_summaries


FIELDNAMES = (
    "experiment",
    "student",
    "method",
    "accuracy",
    "macro_precision",
    "macro_recall",
    "macro_f1",
    "parameter_count",
    "checkpoint_size_mib",
    "best_epoch",
)


def summary_row(experiment: str, student: str, method: str) -> dict[str, str]:
    return {
        "experiment": experiment,
        "student": student,
        "method": method,
        "accuracy": "0.8",
        "macro_precision": "0.8",
        "macro_recall": "0.8",
        "macro_f1": "0.8",
        "parameter_count": "38747139",
        "checkpoint_size_mib": "148.5",
        "best_epoch": "2",
    }


class StudentResultSummaryTests(unittest.TestCase):
    def test_loads_expected_aggregate_rows_without_checkpoint_artifacts(self) -> None:
        rows = [
            summary_row("S2-CE", "S2", "CE"),
            summary_row("S2-SOFT-KD", "S2", "Soft KD"),
        ]
        expected_ids = {"s2-ce", "s2-soft-kd"}
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "summary.csv"
            with path.open("w", encoding="utf-8", newline="") as output:
                writer = csv.DictWriter(output, fieldnames=FIELDNAMES)
                writer.writeheader()
                writer.writerows(rows)

            summaries = load_student_result_summaries(path, expected_ids)

        self.assertEqual(set(summaries), expected_ids)
        self.assertEqual(summaries["s2-soft-kd"]["macro_f1"], 0.8)
        self.assertEqual(summaries["s2-ce"]["parameter_count"], 38_747_139)

    def test_rejects_incomplete_matrix_and_invalid_metrics(self) -> None:
        row = summary_row("S2-CE", "S2", "CE")
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "summary.csv"
            with path.open("w", encoding="utf-8", newline="") as output:
                writer = csv.DictWriter(output, fieldnames=FIELDNAMES)
                writer.writeheader()
                writer.writerow(row)

            with self.assertRaisesRegex(ValueError, "does not match"):
                load_student_result_summaries(path, {"s2-ce", "s2-soft-kd"})

            row["macro_f1"] = "1.5"
            with path.open("w", encoding="utf-8", newline="") as output:
                writer = csv.DictWriter(output, fieldnames=FIELDNAMES)
                writer.writeheader()
                writer.writerow(row)

            with self.assertRaisesRegex(ValueError, "invalid classification metrics"):
                load_student_result_summaries(path, {"s2-ce"})

    def test_missing_summary_is_not_treated_as_a_completed_result(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "missing.csv"
            self.assertEqual(load_student_result_summaries(path, {"s2-ce"}), {})

    def test_cpu_demo_results_load_without_inference_checkpoints(self) -> None:
        metrics = {
            "accuracy": 0.8,
            "macro_precision": 0.8,
            "macro_recall": 0.8,
            "macro_f1": 0.8,
        }
        model = {
            "parameter_count": 100,
            "checkpoint_size_bytes": 1000,
            "best_epoch": 1,
            "validation_metrics": metrics,
            "test_metrics": metrics,
        }
        payload = {
            "status": "completed",
            "mode": "cpu_demo",
            "is_scibert_research": False,
            "teacher_targets": {"source_split": "train"},
            "training_config": {},
            "training_duration_seconds": {"teacher": 1.0, "student": 1.0},
            "teacher": model,
            "student": model,
        }
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory)
            (output_dir / "results.json").write_text(
                json.dumps(payload),
                encoding="utf-8",
            )

            results = load_cpu_demo_results(output_dir)

        self.assertIsNotNone(results)
        self.assertEqual(results["student"]["test_metrics"]["macro_f1"], 0.8)


if __name__ == "__main__":
    unittest.main()
