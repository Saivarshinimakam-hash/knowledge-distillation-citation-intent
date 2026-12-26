"""Generate publication figures and CSV tables from saved project results."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parents[1]
STUDENT_OUTPUTS = PROJECT_ROOT / "outputs" / "students"
TEACHER_METRICS = PROJECT_ROOT / "teacher_outputs" / "metrics.json"
CPU_RESULTS = PROJECT_ROOT / "outputs" / "cpu_demo" / "results.json"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "final_research_results"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def style_axis(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", linewidth=0.7, alpha=0.35)
    ax.set_axisbelow(True)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    student_rows = []
    for result_path in sorted(STUDENT_OUTPUTS.glob("*/result.json")):
        payload = read_json(result_path)
        if payload.get("status") != "completed":
            continue
        test = payload.get("test_metrics", {})
        student_rows.append({
            "experiment": payload["experiment_id"].upper(),
            "student": payload["student"],
            "method": payload["method"],
            "accuracy": test["accuracy"],
            "macro_precision": test["macro_precision"],
            "macro_recall": test["macro_recall"],
            "macro_f1": test["macro_f1"],
            "parameter_count": payload["parameter_count"],
            "checkpoint_size_mib": payload["checkpoint_size_bytes"] / (1024 * 1024),
            "best_epoch": payload["best_epoch"],
        })
    if len(student_rows) != 12:
        raise RuntimeError(f"Expected 12 completed student results; found {len(student_rows)}")

    student_rows.sort(key=lambda row: row["macro_f1"], reverse=True)
    student_fields = list(student_rows[0].keys())
    write_csv(
        OUTPUT_DIR / "student_macro_f1_comparison.csv",
        student_fields,
        student_rows,
    )

    fig, ax = plt.subplots(figsize=(10, 6.5))
    labels = [f"{row['student']}-{row['method']}" for row in student_rows]
    values = [row["macro_f1"] for row in student_rows]
    bars = ax.barh(labels, values, color="#4C78A8")
    ax.invert_yaxis()
    ax.set_xlabel("Test Macro-F1")
    ax.set_ylabel("Student experiment")
    ax.set_xlim(0, 1)
    ax.set_title("SciCite Student Experiment Macro-F1 Comparison")
    style_axis(ax)
    for bar, value in zip(bars, values):
        ax.text(value + 0.008, bar.get_y() + bar.get_height() / 2,
                f"{value:.4f}", va="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "student_macro_f1_comparison.png", dpi=300)
    fig.savefig(OUTPUT_DIR / "student_macro_f1_comparison.pdf")
    plt.close(fig)

    teacher_payload = read_json(TEACHER_METRICS)
    teacher_test = teacher_payload["test_metrics"]
    best = next(row for row in student_rows if row["experiment"].lower() == "s6-feature-kd")
    comparison_rows = [
        {
            "model": "SciBERT teacher",
            "accuracy": teacher_test["accuracy"],
            "macro_precision": teacher_test["macro_precision"],
            "macro_recall": teacher_test["macro_recall"],
            "macro_f1": teacher_test["macro_f1"],
        },
        {
            "model": "S6-Feature-KD",
            "accuracy": best["accuracy"],
            "macro_precision": best["macro_precision"],
            "macro_recall": best["macro_recall"],
            "macro_f1": best["macro_f1"],
        },
    ]
    comparison_fields = list(comparison_rows[0].keys())
    write_csv(
        OUTPUT_DIR / "teacher_vs_best_student.csv",
        comparison_fields,
        comparison_rows,
    )

    metrics = ["accuracy", "macro_precision", "macro_recall", "macro_f1"]
    metric_labels = ["Accuracy", "Macro precision", "Macro recall", "Macro-F1"]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    x = range(len(metrics))
    width = 0.36
    teacher_values = [teacher_payload["test_metrics"][key] for key in metrics]
    student_values = [best[key] for key in metrics]
    ax.bar([position - width / 2 for position in x], teacher_values, width,
           label="SciBERT teacher", color="#4C78A8")
    ax.bar([position + width / 2 for position in x], student_values, width,
           label="S6-Feature-KD", color="#F58518")
    ax.set_xticks(list(x), metric_labels)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Test score")
    ax.set_title("Teacher versus Best Student Performance")
    ax.legend()
    style_axis(ax)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "teacher_vs_best_student.png", dpi=300)
    fig.savefig(OUTPUT_DIR / "teacher_vs_best_student.pdf")
    plt.close(fig)

    size_rows = sorted(
        [
            {
                "experiment": row["experiment"],
                "student": row["student"],
                "method": row["method"],
                "parameter_count": row["parameter_count"],
                "checkpoint_size_mib": row["checkpoint_size_mib"],
            }
            for row in student_rows
        ],
        key=lambda row: (row["student"], row["method"]),
    )
    size_fields = list(size_rows[0].keys())
    write_csv(
        OUTPUT_DIR / "student_model_size_comparison.csv",
        size_fields,
        size_rows,
    )

    fig, ax = plt.subplots(figsize=(9, 6))
    model_labels = [row["experiment"].replace("-", " ", 1) for row in size_rows]
    parameters = [row["parameter_count"] / 1_000_000 for row in size_rows]
    ax.bar(model_labels, parameters, color="#72B7B2")
    ax.set_ylabel("Parameters (millions)")
    ax.set_title("Student Model Parameter Count")
    ax.tick_params(axis="x", rotation=55)
    ax.set_ylim(0, max(parameters) * 1.12)
    style_axis(ax)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "student_model_parameter_comparison.png", dpi=300)
    fig.savefig(OUTPUT_DIR / "student_model_parameter_comparison.pdf")
    plt.close(fig)

    cpu_payload = read_json(CPU_RESULTS)
    cpu_benchmark_rows = []
    for role in ("teacher", "student"):
        benchmark = cpu_payload[role]["cpu_inference"]
        cpu_benchmark_rows.append({
            "model": f"CPU demo {role}",
            "parameter_count": cpu_payload[role]["parameter_count"],
            "checkpoint_size_mib": cpu_payload[role]["checkpoint_size_bytes"] / (1024 * 1024),
            "median_latency_ms": benchmark["median_latency_ms"],
            "p95_latency_ms": benchmark["p95_latency_ms"],
            "throughput_examples_per_second": benchmark["throughput_examples_per_second"],
        })
    cpu_fields = list(cpu_benchmark_rows[0].keys())
    write_csv(
        OUTPUT_DIR / "cpu_demo_inference_benchmark.csv",
        cpu_fields,
        cpu_benchmark_rows,
    )

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    labels = [row["model"] for row in cpu_benchmark_rows]
    median = [row["median_latency_ms"] for row in cpu_benchmark_rows]
    throughput = [row["throughput_examples_per_second"] for row in cpu_benchmark_rows]
    axes[0].bar(labels, median, color="#4C78A8")
    axes[0].set_ylabel("Median latency (ms)")
    axes[0].set_title("CPU Demo Median Inference Latency")
    style_axis(axes[0])
    axes[1].bar(labels, throughput, color="#F58518")
    axes[1].set_ylabel("Examples per second")
    axes[1].set_title("CPU Demo Inference Throughput")
    style_axis(axes[1])
    fig.suptitle("Lightweight CPU Demonstration Benchmark (not SciBERT research)")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "cpu_demo_inference_benchmark.png", dpi=300)
    fig.savefig(OUTPUT_DIR / "cpu_demo_inference_benchmark.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
