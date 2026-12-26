"""Fine-tune the SciBERT reference model on the prepared SciCite splits."""

import argparse
import logging
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from distillation_intent_classification.teacher_trainer import train_teacher


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "teacher_config.json",
        help="Path to the teacher training JSON configuration.",
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=None,
        help="Optional override for the saved tokenized DatasetDict path.",
    )
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    train_teacher(
        project_root=PROJECT_ROOT,
        teacher_config_path=args.config,
        dataset_dir_override=args.dataset_dir,
    )


if __name__ == "__main__":
    main()
