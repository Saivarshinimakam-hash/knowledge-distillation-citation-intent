"""Run or resume one configured student experiment."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from distillation_intent_classification.student_experiment_runner import (
    archive_experiment_output,
    configured_experiments,
    is_valid_completed_result,
    load_experiment_runtime,
    read_experiment_config,
    resolve_project_path,
    run_one_experiment,
)


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "student_experiments.json",
    )
    parser.add_argument("--experiment", required=True, help="For example: s2-soft-kd")
    parser.add_argument("--teacher-checkpoint", type=Path)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--evaluation-batch-size", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--gradient-accumulation-steps", type=int)
    parser.add_argument(
        "--rerun",
        action="store_true",
        help="Archive any prior experiment directory and start from scratch.",
    )
    return parser.parse_args()


def main() -> None:
    args = _arguments()
    config_path = args.config if args.config.is_absolute() else PROJECT_ROOT / args.config
    config = read_experiment_config(config_path)
    experiments = configured_experiments(config)
    experiment = next(
        (item for item in experiments if item["experiment_id"] == args.experiment),
        None,
    )
    if experiment is None:
        raise ValueError(
            f"Unknown experiment {args.experiment!r}; configured IDs: "
            f"{', '.join(item['experiment_id'] for item in experiments)}"
        )
    output_dir = resolve_project_path(config["output_dir"], PROJECT_ROOT) / args.experiment
    result_path = output_dir / "result.json"
    if not args.rerun and is_valid_completed_result(result_path, args.experiment):
        print(f"Skipping completed experiment {args.experiment}.")
        return
    if result_path.exists() and not args.rerun:
        raise ValueError(
            f"Existing result is incomplete or invalid: {result_path}. "
            "Inspect it or pass --rerun to preserve it and start fresh."
        )
    if args.device == "cpu":
        raise RuntimeError(
            "Full SciBERT student research experiments are not supported on CPU. "
            "Use scripts/run_cpu_demo.py for the lightweight local demonstration."
        )
    if not torch.cuda.is_available():
        raise RuntimeError(
            "A CUDA GPU is required for full SciBERT student research training. "
            "No experiment was started; use scripts/run_cpu_demo.py for local CPU training."
        )
    if args.rerun:
        archived = archive_experiment_output(output_dir)
        if archived:
            print(f"Archived prior output at {archived}.")
    training_overrides = {
        "batch_size": args.batch_size,
        "evaluation_batch_size": args.evaluation_batch_size,
        "epochs": args.epochs,
        "learning_rate": args.learning_rate,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
    }
    if args.device:
        config["device"] = args.device
    runtime = load_experiment_runtime(
        config,
        PROJECT_ROOT,
        teacher_checkpoint=args.teacher_checkpoint,
    )
    cache_dir = (
        resolve_project_path(args.cache_dir, PROJECT_ROOT)
        if args.cache_dir
        else None
    )
    result = run_one_experiment(
        experiment,
        config,
        runtime,
        PROJECT_ROOT,
        training_overrides=training_overrides,
        cache_dir=cache_dir,
    )
    print(
        f"Completed {args.experiment}: best epoch {result['best_epoch']}, "
        f"test Macro-F1 {result['test_metrics']['macro_f1']:.4f}"
    )


if __name__ == "__main__":
    main()
