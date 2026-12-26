from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from distillation_intent_classification.trained_predictor import (
    CLASS_NAMES,
    REQUIRED_CHECKPOINT_FILES,
    load_s6_feature_kd_checkpoint,
    missing_checkpoint_files,
    predict_s6_feature_kd,
)


class FakeTokenizer:
    def __init__(self) -> None:
        self.calls = []

    def __call__(self, text: str, **kwargs: object) -> dict[str, torch.Tensor]:
        self.calls.append((text, kwargs))
        return {"input_ids": torch.tensor([[1, 2]])}


class FakeModel:
    def __init__(self, logits: list[float]) -> None:
        self.config = SimpleNamespace(max_position_embeddings=512)
        self.logits = torch.tensor([logits])
        self.grad_enabled_during_forward: bool | None = None

    def __call__(self, **_: torch.Tensor) -> SimpleNamespace:
        self.grad_enabled_during_forward = torch.is_grad_enabled()
        return SimpleNamespace(logits=self.logits)


class TrainedPredictorTests(unittest.TestCase):
    def test_missing_checkpoint_files_are_named_and_loading_stays_local(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            checkpoint_path = Path(temporary) / "s6-feature-kd"
            checkpoint_path.mkdir()

            self.assertEqual(
                missing_checkpoint_files(checkpoint_path),
                REQUIRED_CHECKPOINT_FILES,
            )
            with self.assertRaisesRegex(
                FileNotFoundError,
                "config.json, model.safetensors, tokenizer.json, tokenizer_config.json",
            ):
                load_s6_feature_kd_checkpoint(checkpoint_path)

    def test_empty_text_is_rejected_before_tokenization(self) -> None:
        tokenizer = FakeTokenizer()
        model = FakeModel([1.0, 0.0, -1.0])

        with self.assertRaisesRegex(ValueError, "must not be empty"):
            predict_s6_feature_kd(" \t\n", tokenizer, model)

        self.assertEqual(tokenizer.calls, [])

    def test_prediction_maps_each_class_and_uses_no_grad(self) -> None:
        tokenizer = FakeTokenizer()
        for expected_id, expected_label in enumerate(CLASS_NAMES):
            with self.subTest(expected_label=expected_label):
                logits = [-2.0, -2.0, -2.0]
                logits[expected_id] = 2.0
                model = FakeModel(logits)

                prediction = predict_s6_feature_kd(
                    "A citation sentence for classification.",
                    tokenizer,
                    model,
                )

                self.assertEqual(prediction["predicted_id"], expected_id)
                self.assertEqual(prediction["predicted_label"], expected_label)
                self.assertEqual(
                    set(prediction["probabilities"]),
                    set(CLASS_NAMES),
                )
                self.assertAlmostEqual(
                    sum(prediction["probabilities"].values()),
                    1.0,
                    places=6,
                )
                self.assertFalse(model.grad_enabled_during_forward)

        self.assertTrue(tokenizer.calls)
        self.assertEqual(tokenizer.calls[0][1]["max_length"], 128)


if __name__ == "__main__":
    unittest.main()
