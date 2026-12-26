import sys
from pathlib import Path
import tempfile
import unittest

import torch
from torch.utils.data import DataLoader


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from distillation_intent_classification.measurement_harness import (
    benchmark_latency,
    evaluate_classification,
    measure_model_size,
)


class MeasurementHarnessTests(unittest.TestCase):
    def test_classification_metrics_cover_each_class_and_confusion_matrix(self) -> None:
        result = evaluate_classification(
            [0, 0, 1, 1, 2, 2],
            [0, 1, 1, 2, 2, 0],
            ["Method", "Background", "Result comparison"],
        )

        self.assertEqual(result["accuracy"], 0.5)
        self.assertEqual(result["macro_f1"], 0.5)
        self.assertEqual(
            result["confusion_matrix"],
            [[1, 1, 0], [0, 1, 1], [1, 0, 1]],
        )
        self.assertEqual(result["per_class"]["Background"]["support"], 2)

    def test_classification_metrics_reject_mismatched_labels(self) -> None:
        with self.assertRaisesRegex(ValueError, "equal lengths"):
            evaluate_classification([0, 1], [0], ["Method", "Background"])

    def test_model_size_reports_parameter_counts_and_checkpoint_bytes(self) -> None:
        model = torch.nn.Linear(2, 1)
        model.bias.requires_grad_(False)
        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = Path(temporary) / "weights.bin"
            checkpoint.write_bytes(b"fixture")

            result = measure_model_size(model, checkpoint)

        self.assertEqual(result["total_parameters"], 3)
        self.assertEqual(result["trainable_parameters"], 2)
        self.assertEqual(result["non_trainable_parameters"], 1)
        self.assertEqual(result["checkpoint_size_bytes"], 7)
        self.assertEqual(result["checkpoint_file_count"], 1)

    def test_latency_benchmark_uses_eval_without_gradients_and_restores_mode(self) -> None:
        class TinyModel(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.linear = torch.nn.Linear(2, 1)
                self.observed_modes = []

            def forward(
                self,
                input_ids: torch.Tensor,
                attention_mask: torch.Tensor,
            ) -> torch.Tensor:
                self.observed_modes.append((self.training, torch.is_grad_enabled()))
                return self.linear(input_ids.float())

        model = TinyModel()
        loader = DataLoader(
            [
                {
                    "input_ids": torch.tensor([1, 2]),
                    "attention_mask": torch.tensor([1, 1]),
                    "labels": torch.tensor(0),
                }
            ],
            batch_size=1,
        )

        result = benchmark_latency(
            model,
            loader,
            "cpu",
            batch_size=1,
            warmup=1,
            repeats=3,
        )

        self.assertTrue(all(mode is False and grad is False for mode, grad in model.observed_modes))
        self.assertTrue(model.training)
        self.assertEqual(result["timed_iterations"], 3)
        self.assertEqual(result["examples_processed"], 3)
        self.assertGreater(result["average_latency_ms"], 0)
        self.assertGreater(result["throughput_examples_per_second"], 0)
        self.assertGreaterEqual(
            result["p95_latency_ms"],
            result["median_latency_ms"],
        )


if __name__ == "__main__":
    unittest.main()
