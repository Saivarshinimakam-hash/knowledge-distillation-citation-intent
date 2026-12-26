"""Train and evaluate the lightweight CPU knowledge-distillation demonstration."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from distillation_intent_classification.cpu_demo import (
    load_processed_scicite,
    run_cpu_distillation_demo,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "scicite_tokenized",
        help="Saved SciCite DatasetDict; prepare it with scripts/inspect_scicite.py if absent.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "cpu_demo",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()

    dataset = load_processed_scicite(args.dataset_dir)
    data_config_path = PROJECT_ROOT / "configs" / "data_config.json"
    data_config = json.loads(data_config_path.read_text(encoding="utf-8"))
    result = run_cpu_distillation_demo(
        dataset,
        args.output_dir,
        seed=args.seed,
        epochs=args.epochs,
        batch_size=args.batch_size,
        text_column=data_config["text_column"],
        label_column=data_config["label_column"],
    )
    print("CPU demonstration completed; this is not a SciBERT research result.")
    print(f"Outputs: {args.output_dir.resolve()}")
    print(f"Student test metrics: {result['student']['test_metrics']}")


if __name__ == "__main__":
    main()
