import sys
from pathlib import Path
import unittest

from datasets import ClassLabel, Dataset, DatasetDict, Features, Value


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from distillation_intent_classification.preprocessing import (
    analyze_dataset,
    summarize_tokenized_shapes,
    tokenize_dataset,
)


LABEL_FEATURE = ClassLabel(names=["method", "background", "result"])
FEATURES = Features(
    {
        "string": Value("string"),
        "label": LABEL_FEATURE,
        "id": Value("string"),
    }
)


def make_dataset(texts: list[str | None], labels: list[int]) -> Dataset:
    return Dataset.from_dict(
        {
            "string": texts,
            "label": labels,
            "id": [f"example-{index}" for index in range(len(texts))],
        },
        features=FEATURES,
    )


class FakeTokenizer:
    def __init__(self) -> None:
        self.options = []

    def __call__(
        self,
        texts: list[str],
        *,
        padding: str,
        truncation: bool,
        max_length: int,
    ) -> dict[str, list[list[int]]]:
        self.options.append((padding, truncation, max_length))
        return {
            "input_ids": [[101] + [1] * (max_length - 1) for _ in texts],
            "attention_mask": [[1] * max_length for _ in texts],
        }


class PreprocessingTests(unittest.TestCase):
    def test_analysis_reports_label_mapping_invalid_text_and_split_overlap(self) -> None:
        data = DatasetDict(
            {
                "train": make_dataset(
                    ["Same context", " same CONTEXT ", None, "   ", "bad\ufffd\x00"],
                    [0, 1, 2, 1, 2],
                ),
                "validation": make_dataset(["same context"], [1]),
                "test": make_dataset(["unique context"], [2]),
            }
        )

        result = analyze_dataset(
            data,
            text_column="string",
            label_column="label",
            project_label_names={"result": "result_comparison"},
        )

        self.assertEqual(
            result["label_to_id"],
            {"method": 0, "background": 1, "result": 2},
        )
        train = result["splits"]["train"]
        self.assertEqual(train["text_quality"]["missing"], 1)
        self.assertEqual(train["text_quality"]["empty_or_whitespace"], 1)
        self.assertEqual(train["text_quality"]["replacement_character"], 1)
        self.assertEqual(train["text_quality"]["null_character"], 1)
        self.assertEqual(train["text_quality"]["invalid_text_rows"], 3)
        self.assertEqual(
            train["duplicate_text_rows"]["normalized_trimmed_casefolded"],
            1,
        )
        self.assertEqual(result["cross_split_duplicate_text_count"], 1)

    def test_tokenization_keeps_original_splits_and_uses_fixed_length(self) -> None:
        data = DatasetDict(
            {
                "train": make_dataset(["a train sentence"], [0]),
                "validation": make_dataset(["a validation sentence"], [1]),
                "test": make_dataset(["a test sentence"], [2]),
            }
        )
        tokenizer = FakeTokenizer()

        tokenized = tokenize_dataset(data, tokenizer, "string", 128)

        self.assertEqual(list(tokenized.keys()), ["train", "validation", "test"])
        self.assertEqual(
            {name: len(split) for name, split in tokenized.items()},
            {name: len(split) for name, split in data.items()},
        )
        self.assertEqual(tokenized["train"][0]["string"], "a train sentence")
        self.assertEqual(tokenizer.options[0], ("max_length", True, 128))
        self.assertEqual(
            summarize_tokenized_shapes(tokenized, 128),
            {
                "train": {"input_ids": [1, 128], "attention_mask": [1, 128]},
                "validation": {"input_ids": [1, 128], "attention_mask": [1, 128]},
                "test": {"input_ids": [1, 128], "attention_mask": [1, 128]},
            },
        )


if __name__ == "__main__":
    unittest.main()
