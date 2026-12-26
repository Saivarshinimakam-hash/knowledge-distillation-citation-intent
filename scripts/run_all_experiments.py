"""Run the 12 configured student experiments sequentially."""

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
        help="Archive existing experiment directories and rerun them from scratch.",
    )
    return parser.parse_args()


def main() -> None:
    args = _arguments()
    config_path = args.config if args.config.is_absolute() else PROJECT_ROOT / args.config
    config = read_experiment_config(config_path)
    experiments = configured_experiments(config)
    if args.device:
        config["device"] = args.device
    output_root = resolve_project_path(config["output_dir"], PROJECT_ROOT)

    pending = []
    for experiment in experiments:
        output_dir = output_root / experiment["experiment_id"]
        result_path = output_dir / "result.json"
        if args.rerun:
            pending.append(experiment)
        elif is_valid_completed_result(result_path, experiment["experiment_id"]):
            print(f"Skipping completed experiment {experiment['experiment_id']}.")
            continue
        elif result_path.exists():
            raise ValueError(
                f"Existing result is incomplete or invalid: {result_path}. "
                "Inspect it or pass --rerun to preserve it and start fresh."
            )
        pending.append(experiment)

    if not pending:
        print("All 12 experiments already have valid completed results.")
        return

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
        for experiment in pending:
            archive_experiment_output(output_root / experiment["experiment_id"])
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
    overrides = {
        "batch_size": args.batch_size,
        "evaluation_batch_size": args.evaluation_batch_size,
        "epochs": args.epochs,
        "learning_rate": args.learning_rate,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
    }
    for index, experiment in enumerate(pending, start=1):
        print(f"[{index}/{len(pending)}] Running {experiment['experiment_id']}.")
        result = run_one_experiment(
            experiment,
            config,
            runtime,
            PROJECT_ROOT,
            training_overrides=overrides,
            cache_dir=cache_dir,
        )
        print(
            f"Completed {experiment['experiment_id']}: best epoch "
            f"{result['best_epoch']}, test Macro-F1 "
            f"{result['test_metrics']['macro_f1']:.4f}"
        )


if __name__ == "__main__":
    main()
