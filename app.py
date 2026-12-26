"""Streamlit dashboard for the citation-intent knowledge-distillation project."""

from __future__ import annotations

import ast
import csv
import json
import math
import re
from pathlib import Path
import sys
from typing import Any

import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_CONFIG_PATH = PROJECT_ROOT / "configs" / "data_config.json"
TEACHER_CONFIG_PATH = PROJECT_ROOT / "configs" / "teacher_config.json"
DATA_STATISTICS_PATH = PROJECT_ROOT / "outputs" / "dataset_statistics.json"
STUDENT_EXPERIMENTS_PATH = PROJECT_ROOT / "configs" / "student_experiments.json"
STUDENT_OUTPUTS_PATH = PROJECT_ROOT / "outputs" / "students"
STUDENT_RESULTS_SUMMARY_PATH = (
    PROJECT_ROOT / "outputs" / "final_research_results"
    / "student_macro_f1_comparison.csv"
)
CPU_DEMO_OUTPUTS_PATH = PROJECT_ROOT / "outputs" / "cpu_demo"
S6_FEATURE_KD_CHECKPOINT_PATH = PROJECT_ROOT / "models" / "s6-feature-kd"
S6_FEATURE_KD_RESULTS = {
    "test_accuracy": 0.8644432490586337,
    "test_macro_f1": 0.8539398383456592,
    "parameter_count": 67_098_627,
    "checkpoint_size_mib": 256.665,
    "teacher_test_macro_f1": 0.855872,
}
BASELINE_RECORD_PATH = PROJECT_ROOT / "docs" / "teacher_baseline_record.md"
STUDENT_DESIGN_PATH = (
    PROJECT_ROOT / "docs" / "student_architecture_and_experiment_design.md"
)


def read_json(path: Path) -> dict[str, Any] | None:
    """Read an optional project JSON file and report malformed data explicitly."""
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid JSON in {path}: {error}") from error
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}.")
    return value


def load_student_result_summaries(
    path: Path,
    expected_experiment_ids: set[str],
) -> dict[str, dict[str, Any]]:
    """Load the published aggregate CSV without implying checkpoints are present."""
    if not path.is_file():
        return {}

    required_fields = {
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
    }
    try:
        with path.open(encoding="utf-8", newline="") as source:
            reader = csv.DictReader(source)
            if reader.fieldnames is None or not required_fields.issubset(
                reader.fieldnames
            ):
                raise ValueError("The CSV is missing required result columns.")

            summaries: dict[str, dict[str, Any]] = {}
            for row in reader:
                student = row["student"].strip()
                method = row["method"].strip()
                experiment_id = row["experiment"].strip().casefold()
                expected_id = f"{student.lower()}-{method.lower().replace(' ', '-')}"
                if experiment_id != expected_id:
                    raise ValueError(
                        f"Experiment ID does not match its student/method: "
                        f"{experiment_id}."
                    )
                if experiment_id in summaries:
                    raise ValueError(f"Duplicate experiment summary: {experiment_id}.")

                metrics = {
                    key: float(row[key])
                    for key in (
                        "accuracy",
                        "macro_precision",
                        "macro_recall",
                        "macro_f1",
                    )
                }
                if any(
                    not math.isfinite(value) or not 0.0 <= value <= 1.0
                    for value in metrics.values()
                ):
                    raise ValueError(
                        f"Experiment {experiment_id} has invalid classification metrics."
                    )

                parameter_count = int(row["parameter_count"])
                checkpoint_size_mib = float(row["checkpoint_size_mib"])
                best_epoch = int(row["best_epoch"])
                if (
                    parameter_count <= 0
                    or not math.isfinite(checkpoint_size_mib)
                    or checkpoint_size_mib <= 0
                    or best_epoch <= 0
                ):
                    raise ValueError(
                        f"Experiment {experiment_id} has invalid model metadata."
                    )
                summaries[experiment_id] = {
                    **metrics,
                    "parameter_count": parameter_count,
                    "checkpoint_size_mib": checkpoint_size_mib,
                    "best_epoch": best_epoch,
                }
    except (OSError, csv.Error, KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Invalid student result summary at {path}: {error}") from error

    actual_ids = set(summaries)
    if actual_ids != expected_experiment_ids:
        missing = sorted(expected_experiment_ids - actual_ids)
        unexpected = sorted(actual_ids - expected_experiment_ids)
        raise ValueError(
            "Student result summary does not match the configured experiment "
            f"matrix; missing={missing}, unexpected={unexpected}."
        )
    return summaries


def project_path(path: str | Path) -> Path:
    resolved = Path(path)
    return resolved if resolved.is_absolute() else PROJECT_ROOT / resolved


def display_path(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def markdown_table_after(text: str, heading: str) -> list[dict[str, str]]:
    """Return the first Markdown table following a heading."""
    title = re.sub(r"^\d+(?:\.\d+)*\s+", "", heading.lstrip("#").strip())
    heading_pattern = re.compile(
        rf"^#{{1,6}}\s+(?:\d+(?:\.\d+)*\s+)?{re.escape(title)}\s*$",
        flags=re.MULTILINE,
    )
    match = heading_pattern.search(text)
    if match is None:
        return []
    section = text[match.end():]
    section = re.split(r"\n#{1,6}\s", section, maxsplit=1)[0]
    table_lines = []
    for line in section.splitlines():
        if line.strip().startswith("|"):
            table_lines.append(line.strip())
        elif table_lines:
            break
    parsed_rows = []
    for line in table_lines:
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if cells and all(re.fullmatch(r":?-{3,}:?", cell) for cell in cells):
            continue
        parsed_rows.append(cells)
    if len(parsed_rows) < 2:
        return []
    headers = parsed_rows[0]
    return [
        dict(zip(headers, row))
        for row in parsed_rows[1:]
        if len(row) == len(headers)
    ]


def numeric_value(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def metric_value(metrics: dict[str, Any], key: str) -> float | None:
    value = numeric_value(metrics.get(key))
    return value


def load_teacher_metrics(
    teacher_config: dict[str, Any],
) -> tuple[dict[str, Any] | None, str | None]:
    """Prefer generated metrics JSON; fall back to the recorded baseline."""
    configured_metrics = project_path(teacher_config["outputs"]["metrics_file"])
    candidate_paths = (
        configured_metrics,
        PROJECT_ROOT / "teacher_outputs" / "metrics.json",
    )
    for path in candidate_paths:
        payload = read_json(path)
        if payload is not None:
            metrics = payload.get("test_metrics", payload)
            if not isinstance(metrics, dict):
                raise ValueError(f"Test metrics in {path} must be a JSON object.")
            if "best_epoch" in payload:
                metrics = {**metrics, "best_epoch": payload["best_epoch"]}
            return metrics, display_path(path)
    if not BASELINE_RECORD_PATH.is_file():
        return None, None
    baseline_text = BASELINE_RECORD_PATH.read_text(encoding="utf-8")
    metric_rows = markdown_table_after(
        baseline_text,
        "## 5. Final test results",
    )
    per_class_rows = markdown_table_after(
        baseline_text,
        "### Per-class results",
    )
    if not metric_rows:
        return None, None

    metrics: dict[str, Any] = {}
    metric_keys = {
        "accuracy": "accuracy",
        "macro precision": "macro_precision",
        "macro recall": "macro_recall",
        "macro-f1": "macro_f1",
    }
    for row in metric_rows:
        key = metric_keys.get(row.get("Metric", "").strip().casefold())
        if key is not None:
            value = numeric_value(row.get("Value"))
            if value is not None:
                metrics[key] = value

    if per_class_rows:
        metrics["per_class"] = {
            row["Class"]: {
                "precision": numeric_value(row.get("Precision")),
                "recall": numeric_value(row.get("Recall")),
                "f1": numeric_value(row.get("F1")),
                "support": numeric_value(row.get("Support")),
            }
            for row in per_class_rows
            if row.get("Class")
        }

    matrix_match = re.search(
        r"## 6\. Confusion matrix.*?```text\s*(\[\[.*?\]\])\s*```",
        baseline_text,
        flags=re.DOTALL,
    )
    if matrix_match:
        try:
            metrics["confusion_matrix"] = ast.literal_eval(matrix_match.group(1))
        except (SyntaxError, ValueError) as error:
            raise ValueError("Invalid confusion matrix in teacher baseline record.") from error
        metrics["confusion_matrix_labels"] = [
            item["display_name"] for item in teacher_config["classes"]
        ]
    return metrics, display_path(BASELINE_RECORD_PATH)


def load_training_history(
    teacher_config: dict[str, Any],
) -> tuple[dict[str, Any] | None, str | None]:
    path = project_path(teacher_config["outputs"]["training_history_file"])
    history = read_json(path)
    if history is None:
        return None, None
    return history, display_path(path)


def load_dataset_statistics() -> dict[str, Any] | None:
    return read_json(DATA_STATISTICS_PATH)


def load_cpu_demo_results(
    output_dir: Path = CPU_DEMO_OUTPUTS_PATH,
) -> dict[str, Any] | None:
    """Return a valid saved CPU-demo summary, whether or not weights are present."""
    payload = read_json(output_dir / "results.json")
    if (
        payload is None
        or payload.get("status") != "completed"
        or payload.get("mode") != "cpu_demo"
        or payload.get("is_scibert_research") is not False
    ):
        return None
    targets = payload.get("teacher_targets")
    if (
        not isinstance(targets, dict)
        or targets.get("source_split") != "train"
        or not isinstance(payload.get("training_config"), dict)
        or not isinstance(payload.get("training_duration_seconds"), dict)
    ):
        return None
    for role in ("teacher", "student"):
        model = payload.get(role)
        duration = numeric_value(payload["training_duration_seconds"].get(role))
        if (
            not isinstance(model, dict)
            or not isinstance(model.get("parameter_count"), int)
            or model["parameter_count"] <= 0
            or not isinstance(model.get("checkpoint_size_bytes"), int)
            or model["checkpoint_size_bytes"] <= 0
            or not isinstance(model.get("best_epoch"), int)
            or model["best_epoch"] <= 0
            or duration is None
            or not math.isfinite(duration)
            or duration < 0
        ):
            return None
        for split in ("validation", "test"):
            metrics = model.get(f"{split}_metrics")
            if not isinstance(metrics, dict) or any(
                (value := metric_value(metrics, key)) is None
                or not math.isfinite(value)
                for key in ("accuracy", "macro_precision", "macro_recall", "macro_f1")
            ):
                return None
    return payload


def valid_research_result(
    payload: dict[str, Any] | None,
    result_path: Path,
    experiment_id: str,
) -> bool:
    """Require a result, metrics, and saved Hugging Face model before reporting completion."""
    if (
        payload is None
        or payload.get("status") != "completed"
        or payload.get("experiment_id") != experiment_id
        or not isinstance(payload.get("training_config"), dict)
        or not isinstance(payload.get("best_epoch"), int)
        or payload.get("best_epoch") <= 0
        or not isinstance(payload.get("parameter_count"), int)
        or not isinstance(payload.get("checkpoint_size_bytes"), int)
    ):
        return False
    metrics = payload.get("test_metrics")
    if not isinstance(metrics, dict) or any(
        metric_value(metrics, key) is None
        or not math.isfinite(metric_value(metrics, key))
        for key in ("accuracy", "macro_precision", "macro_recall", "macro_f1")
    ):
        return False
    checkpoint_value = payload.get("checkpoint")
    if not isinstance(checkpoint_value, str):
        return False
    checkpoint = result_path.parent / checkpoint_value
    per_class = metrics.get("per_class")
    confusion_matrix = metrics.get("confusion_matrix")
    return (
        get_checkpoint_files(checkpoint)
        and (checkpoint / "tokenizer_config.json").is_file()
        and isinstance(per_class, dict)
        and len(per_class) == 3
        and isinstance(confusion_matrix, list)
        and len(confusion_matrix) == 3
        and all(isinstance(row, list) and len(row) == 3 for row in confusion_matrix)
    )


def completed_research_experiment_count() -> int:
    config = read_json(STUDENT_EXPERIMENTS_PATH) or {}
    experiments = config.get("experiments", [])
    if not isinstance(experiments, list):
        return 0
    completed = 0
    for experiment in experiments:
        if not isinstance(experiment, dict):
            continue
        student = experiment.get("student")
        method = experiment.get("method")
        if not isinstance(student, str) or not isinstance(method, str):
            continue
        experiment_id = f"{student.lower()}-{method.lower().replace(' ', '-')}"
        result_path = STUDENT_OUTPUTS_PATH / experiment_id / "result.json"
        if valid_research_result(
            read_json(result_path),
            result_path,
            experiment_id,
        ):
            completed += 1
    return completed


def parse_model_design() -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    if not STUDENT_DESIGN_PATH.is_file():
        return [], []
    design_text = STUDENT_DESIGN_PATH.read_text(encoding="utf-8")
    student_architecture = markdown_table_after(
        design_text,
        "### Student configurations",
    )
    verified_models = markdown_table_after(
        design_text,
        "### Verified model construction",
    )
    return student_architecture, verified_models


def get_checkpoint_files(path: Path) -> bool:
    if not path.is_dir() or not (path / "config.json").is_file():
        return False
    return any(path.glob("*.safetensors")) or any(path.glob("pytorch_model*.bin"))


def discover_checkpoints(
    teacher_config: dict[str, Any],
) -> list[tuple[str, Path, str]]:
    """Find local Hugging Face model folders without downloading anything."""
    checkpoints: list[tuple[str, Path, str]] = []
    seen: set[Path] = set()

    student_roots = (
        PROJECT_ROOT / "artifacts" / "student",
        PROJECT_ROOT / "artifacts" / "students",
        PROJECT_ROOT / "student_outputs",
        PROJECT_ROOT / "outputs" / "student",
        PROJECT_ROOT / "outputs" / "students",
    )
    for root in student_roots:
        if not root.is_dir():
            continue
        for config_path in root.rglob("config.json"):
            checkpoint_path = config_path.parent.resolve()
            if checkpoint_path in seen or not get_checkpoint_files(checkpoint_path):
                continue
            seen.add(checkpoint_path)
            relative = checkpoint_path.relative_to(PROJECT_ROOT)
            checkpoints.append(
                (f"Student checkpoint - {relative}", checkpoint_path, "student")
            )

    teacher_candidates = (
        project_path(teacher_config["outputs"]["artifact_dir"]) / "best_model",
        PROJECT_ROOT / "teacher_outputs" / "artifacts" / "best_model",
    )
    for checkpoint_path in teacher_candidates:
        checkpoint_path = checkpoint_path.resolve()
        if checkpoint_path in seen or not get_checkpoint_files(checkpoint_path):
            continue
        seen.add(checkpoint_path)
        checkpoints.append(
            (
                f"Teacher baseline - {display_path(checkpoint_path)}",
                checkpoint_path,
                "teacher",
            )
        )
    return checkpoints


@st.cache_resource(show_spinner=False)
def load_s6_feature_kd_model(checkpoint_path: str):
    """Load only the local S6-Feature-KD checkpoint; never download or fall back."""
    sys.path.insert(0, str(PROJECT_ROOT / "src"))
    from distillation_intent_classification.trained_predictor import (
        load_s6_feature_kd_checkpoint,
    )

    return load_s6_feature_kd_checkpoint(Path(checkpoint_path))


@st.cache_resource(show_spinner=False)
def load_local_cpu_demo(checkpoint_path: str):
    """Load a saved CPU demonstration student without downloading artifacts."""
    sys.path.insert(0, str(PROJECT_ROOT / "src"))
    from distillation_intent_classification.cpu_demo import (
        load_cpu_demo_checkpoint,
        predict_cpu_demo,
    )

    model, config = load_cpu_demo_checkpoint(Path(checkpoint_path))
    return model, config, predict_cpu_demo


def render_home(
    data_config: dict[str, Any],
    teacher_config: dict[str, Any],
    dataset_statistics: dict[str, Any] | None,
    teacher_metrics: dict[str, Any] | None,
    metric_source: str | None,
    checkpoints: list[tuple[str, Path, str]],
    cpu_demo_results: dict[str, Any] | None,
    s6_checkpoint_available: bool,
) -> None:
    st.title("Citation Intent Classification")
    st.write(
        "Classify academic citation sentences into Method, Background, or "
        "Result comparison using knowledge distillation."
    )
    st.info(
        "Classify a citation sentence as **Method**, **Background**, or "
        "**Result comparison**."
    )

    train_count = None
    if dataset_statistics:
        train_count = (
            dataset_statistics.get("splits", {})
            .get("train", {})
            .get("num_examples")
        )
    test_accuracy = (
        metric_value(teacher_metrics, "accuracy") if teacher_metrics else None
    )
    teacher_checkpoint_available = any(
        kind == "teacher" for _, _, kind in checkpoints
    )
    completed_student_experiments = completed_research_experiment_count()

    columns = st.columns(4)
    columns[0].metric(
        "Training examples",
        f"{train_count:,}" if isinstance(train_count, int) else "Pending",
    )
    columns[1].metric(
        "Teacher test accuracy",
        f"{test_accuracy:.3f}" if test_accuracy is not None else "Pending",
    )
    columns[2].metric(
        "Research experiments",
        f"{completed_student_experiments}/12",
    )
    columns[3].metric(
        "S6-Feature-KD checkpoint",
        "Available" if s6_checkpoint_available else "Missing",
    )
    st.caption(
        f"Teacher metric source: {metric_source or 'Pending'} | "
        f"Dataset: {data_config['dataset']['repository']} | "
        f"Model: {teacher_config['model_repository']}"
    )
    st.caption(
        "Execution modes are reported separately: the CPU demonstration is a "
        "small hashed-text model, not an S2/S4/S6 SciBERT experiment."
    )

    st.subheader("Project status")
    status_rows = [
        {"Area": "Dataset preparation", "Status": "Available" if dataset_statistics else "Pending"},
        {"Area": "Documented SciBERT teacher baseline", "Status": "Available" if teacher_metrics else "Pending"},
        {
            "Area": "SciBERT teacher checkpoint",
            "Status": "Available" if teacher_checkpoint_available else "Pending",
        },
        {
            "Area": "CPU distillation demonstration",
            "Status": "Completed" if cpu_demo_results else "Pending",
        },
        {
            "Area": "SciBERT student research experiments",
            "Status": f"{completed_student_experiments}/12 completed",
        },
        {
            "Area": "S6-Feature-KD predictor checkpoint",
            "Status": "Available" if s6_checkpoint_available else "Pending",
        },
    ]
    st.dataframe(
        status_rows,
        hide_index=True,
        width="stretch",
        alt="Availability of dataset, teacher, CPU demo, research experiments, and predictor artifacts",
    )
    st.subheader("Workflow")
    st.markdown(
        "1. Prepare and validate the free SciCite dataset.\n"
        "2. Run the lightweight CPU demonstration with "
        "`python scripts/run_cpu_demo.py`.\n"
        "3. For research mode, provide the real SciBERT teacher checkpoint, "
        "verified training-only teacher cache, and CUDA GPU.\n"
        "4. Compare only saved, completed results; missing runs stay Pending."
    )


def render_dataset_overview(
    data_config: dict[str, Any],
    teacher_config: dict[str, Any],
    statistics: dict[str, Any] | None,
) -> None:
    st.title("Dataset Overview")
    st.write("Dataset and split statistics loaded from the project's saved outputs.")
    if statistics is None:
        st.warning(
            f"Dataset statistics are not available at "
            f"`{DATA_STATISTICS_PATH.relative_to(PROJECT_ROOT)}`."
        )
        return

    splits = statistics.get("splits", {})
    label_names = {
        item["dataset_label"]: item["display_name"]
        for item in teacher_config["classes"]
    }
    total_examples = sum(
        split.get("num_examples", 0)
        for split in splits.values()
        if isinstance(split.get("num_examples", 0), int)
    )
    columns = st.columns(4)
    columns[0].metric("Total examples", f"{total_examples:,}")
    for index, split_name in enumerate(("train", "validation", "test"), start=1):
        count = splits.get(split_name, {}).get("num_examples")
        columns[index].metric(
            f"{split_name.title()} examples",
            f"{count:,}" if isinstance(count, int) else "Pending",
        )

    st.subheader("Class distribution")
    chart_data = {
        split_name.title(): []
        for split_name in ("train", "validation", "test")
    }
    table_rows = []
    for label, display_name in label_names.items():
        normalized_label = label.casefold()
        for split_name in ("train", "validation", "test"):
            split = splits.get(split_name, {})
            class_info = split.get("class_distribution", {}).get(
                normalized_label,
                {},
            )
            count = class_info.get("count", 0)
            chart_data[split_name.title()].append(count)
            table_rows.append(
                {
                    "Split": split_name.title(),
                    "Intent": display_name,
                    "Examples": count,
                    "Share (%)": class_info.get("percentage", "Pending"),
                }
            )
    if chart_data:
        intent_order = ", ".join(label_names.values())
        chart_rows = [
            {
                "Intent": display_name,
                **{
                    split_name: chart_data[split_name][index]
                    for split_name in chart_data
                },
            }
            for index, display_name in enumerate(label_names.values())
        ]
        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis", "valueFormatter": "%,d examples"},
                "legend": {"bottom": 0},
                "dataset": {"source": chart_rows},
                "xAxis": {"type": "category", "name": "Citation intent"},
                "yAxis": {"type": "value", "name": "Examples", "min": 0},
                "series": [
                    {
                        "type": "bar",
                        "name": split_name,
                        "encode": {"x": "Intent", "y": split_name},
                    }
                    for split_name in chart_data
                ],
            },
            alt="SciCite train, validation, and test class counts for Method, Background, and Result comparison",
        )
        st.caption(
            "Within each split, the bars follow this intent order: "
            f"{intent_order}."
        )
        st.dataframe(
            table_rows,
            hide_index=True,
            width="stretch",
            alt="SciCite example counts and percentages by split and citation intent",
        )

    st.subheader("Dataset details")
    st.write(
        {
            "Dataset": data_config["dataset"]["repository"],
            "Dataset revision": data_config["dataset"]["revision"],
            "Tokenizer": data_config["tokenizer"]["repository"],
            "Tokenizer revision": data_config["tokenizer"]["revision"],
            "Maximum sequence length": data_config["max_sequence_length"],
            "Random seed": data_config["seed"],
        }
    )
    st.subheader("Citation examples")
    sample_rows = []
    for split_name in ("train", "validation", "test"):
        split_info = splits.get(split_name, {})
        for sample in split_info.get("sample_records", [])[:2]:
            label = str(sample.get("label", "")).casefold()
            sample_rows.append(
                {
                    "Split": split_name.title(),
                    "Intent": label_names.get(label, label or "Unknown"),
                    "Citation sentence": sample.get("text", ""),
                }
            )
    if sample_rows:
        st.dataframe(
            sample_rows,
            hide_index=True,
            width="stretch",
            alt="Example SciCite citation sentences and their labeled intents",
        )
    else:
        st.info("No saved sample citation sentences are available.")
    st.subheader("Intent label guide")
    st.dataframe(
        [
            {"Label ID": 0, "Intent": "Method", "Description": "Refers to a method, tool, or approach."},
            {"Label ID": 1, "Intent": "Background", "Description": "Provides context or prior background."},
            {"Label ID": 2, "Intent": "Result comparison", "Description": "Compares findings, results, or conclusions."},
        ],
        hide_index=True,
        width="stretch",
        alt="Definitions for the Method, Background, and Result comparison labels",
    )
    overlap_count = statistics.get("cross_split_duplicate_text_count")
    if overlap_count is not None:
        st.caption(
            f"Saved preprocessing statistics report {overlap_count} normalized "
            "train/validation text overlaps; original split membership is preserved."
        )


def render_teacher_results(
    teacher_config: dict[str, Any],
    metrics: dict[str, Any] | None,
    metric_source: str | None,
    history: dict[str, Any] | None,
    history_source: str | None,
    checkpoints: list[tuple[str, Path, str]],
) -> None:
    st.title("Teacher Results")
    st.write("Verified SciBERT teacher baseline and checkpoint status.")
    if metrics is None:
        st.info("Teacher test results: Pending. No metrics output or baseline record was found.")
    else:
        if metric_source and metric_source.endswith(".md"):
            st.caption(
                f"Using the completed baseline record at `{metric_source}`; "
                "a generated metrics JSON file is not present locally."
            )
        else:
            st.caption(f"Metrics source: `{metric_source}`")
        columns = st.columns(4)
        for column, title, key in zip(
            columns,
            ("Accuracy", "Macro precision", "Macro recall", "Macro-F1"),
            ("accuracy", "macro_precision", "macro_recall", "macro_f1"),
        ):
            value = metric_value(metrics, key)
            column.metric(title, f"{value:.4f}" if value is not None else "Pending")

        per_class = metrics.get("per_class")
        if isinstance(per_class, dict) and per_class:
            st.subheader("Per-class test results")
            rows = [
                {"Intent": label, **values}
                for label, values in per_class.items()
                if isinstance(values, dict)
            ]
            st.dataframe(rows, hide_index=True, width="stretch", alt="Teacher precision, recall, F1, and support for all three citation intents")
            if rows:
                st.echarts_chart(
                    {
                        "legend": {"bottom": 0},
                        "tooltip": {"trigger": "axis", "valueFormatter": "percent"},
                        "dataset": {"source": rows},
                        "xAxis": {"type": "category", "data": [row["Intent"] for row in rows]},
                        "yAxis": {"type": "value", "min": 0, "max": 1},
                        "series": [
                            {"type": "bar", "name": "Precision", "encode": {"x": "Intent", "y": "precision"}},
                            {"type": "bar", "name": "Recall", "encode": {"x": "Intent", "y": "recall"}},
                            {"type": "bar", "name": "F1", "encode": {"x": "Intent", "y": "f1"}},
                        ],
                    },
                    alt="Teacher per-class precision, recall, and F1 for Method, Background, and Result comparison",
                )

        confusion_matrix = metrics.get("confusion_matrix")
        if isinstance(confusion_matrix, list):
            st.subheader("Confusion matrix")
            labels = metrics.get(
                "confusion_matrix_labels",
                [item["display_name"] for item in teacher_config["classes"]],
            )
            st.dataframe(
                [
                    {"Actual intent": label, **dict(zip(labels, row))}
                    for label, row in zip(labels, confusion_matrix)
                ],
                hide_index=True,
                width="stretch",
                alt="Teacher confusion matrix comparing actual and predicted citation intents",
            )
            heatmap_rows = [
                {"Actual": actual, "Predicted": predicted, "Count": int(confusion_matrix[i][j])}
                for i, actual in enumerate(labels)
                for j, predicted in enumerate(labels)
            ]
            st.echarts_chart(
                {
                    "tooltip": {},
                    "grid": {"height": "72%", "top": 20},
                    "xAxis": {"type": "category", "data": labels, "name": "Predicted"},
                    "yAxis": {"type": "category", "data": labels, "name": "Actual"},
                    "visualMap": {"min": 0, "max": max(max(row) for row in confusion_matrix), "calculable": False, "orient": "horizontal", "left": "center", "bottom": 0},
                    "series": [{
                        "type": "heatmap",
                        "data": [{"value": [j, i, int(confusion_matrix[i][j])]} for i in range(len(labels)) for j in range(len(labels))],
                        "label": {"show": True},
                    }],
                },
                alt="Teacher confusion matrix heatmap with actual intents by row and predicted intents by column",
            )

    st.subheader("Teacher model")
    st.write(
        {
            "Model": teacher_config["model_repository"],
            "Model revision": teacher_config["model_revision"],
            "Best epoch": (
                metrics.get("best_epoch", "2 (baseline record)")
                if metric_source and metric_source.endswith(".md")
                else metrics.get("best_epoch", "Pending")
                if metrics
                else "Pending"
            ),
            "Class labels": {
                str(item["id"]): item["display_name"]
                for item in teacher_config["classes"]
            },
        }
    )
    if history is not None:
        st.subheader("Training history")
        st.caption(f"History source: `{history_source}`")
        epochs = history.get("epochs", [])
        if epochs:
            history_rows = []
            for item in epochs:
                validation = item.get("validation_metrics", {})
                history_rows.append(
                    {
                        "Epoch": item.get("epoch"),
                        "Training loss": item.get("training_loss"),
                        "Validation accuracy": validation.get("accuracy"),
                        "Validation Macro-F1": validation.get("macro_f1"),
                        "Selected as best": item.get("selected_as_best"),
                    }
                )
            st.dataframe(history_rows, hide_index=True, width="stretch", alt="SciBERT teacher training and validation history for epochs one through three")
            st.echarts_chart(
                {
                    "legend": {"bottom": 0},
                    "tooltip": {"trigger": "axis", "valueFormatter": "percent"},
                    "dataset": {"source": history_rows},
                    "xAxis": {"type": "category", "name": "Epoch"},
                    "yAxis": {"type": "value", "min": 0, "max": 1},
                    "series": [
                        {"type": "line", "name": "Validation accuracy", "encode": {"x": "Epoch", "y": "Validation accuracy"}},
                        {"type": "line", "name": "Validation Macro-F1", "encode": {"x": "Epoch", "y": "Validation Macro-F1"}},
                    ],
                },
                alt="Teacher validation accuracy and Macro-F1 across epochs, with epoch two best",
            )
    else:
        st.caption("Local teacher training-history JSON: Pending.")

    teacher_checkpoint = next(
        (path for _, path, kind in checkpoints if kind == "teacher"),
        None,
    )
    if teacher_checkpoint:
        st.success(f"Local teacher checkpoint available: `{teacher_checkpoint}`")
    else:
        st.info(
            "The verified teacher results are documented, but the trained model "
            "checkpoint is not available in this project folder."
        )


def render_student_comparison(
    cpu_demo_results: dict[str, Any] | None,
) -> None:
    st.title("Student Model Comparison")
    st.write(
        "Architecture information is taken from the verified design record. "
        "Completed SciBERT results and the lightweight CPU demonstration are "
        "kept separate."
    )
    st.subheader("Reported best student: S6-Feature-KD")
    st.caption(
        "Reported metrics are the verified S6-Feature-KD research results. "
        "The real predictor requires the separately obtained local checkpoint; "
        "model weights are not included in the GitHub source snapshot."
    )
    result_columns = st.columns(5)
    result_columns[0].metric(
        "Test accuracy",
        f"{S6_FEATURE_KD_RESULTS['test_accuracy']:.4f}",
    )
    result_columns[1].metric(
        "Test Macro-F1",
        f"{S6_FEATURE_KD_RESULTS['test_macro_f1']:.4f}",
    )
    result_columns[2].metric(
        "Parameters",
        f"{S6_FEATURE_KD_RESULTS['parameter_count']:,}",
    )
    result_columns[3].metric(
        "Checkpoint size",
        f"~{S6_FEATURE_KD_RESULTS['checkpoint_size_mib']:.2f} MiB",
    )
    result_columns[4].metric(
        "Teacher test Macro-F1",
        f"{S6_FEATURE_KD_RESULTS['teacher_test_macro_f1']:.4f}",
    )
    architectures, verified_models = parse_model_design()
    if not architectures:
        st.warning("Student architecture details are not available in the design document.")
    else:
        st.subheader("Documented student architectures")
        st.dataframe(
            architectures,
            hide_index=True,
            width="stretch",
            alt="Documented student layer counts and teacher-layer initialization mappings",
        )
    parameter_counts = {
        row.get("Model"): row.get("Parameters")
        for row in verified_models
        if row.get("Model")
    }
    experiment_config = read_json(STUDENT_EXPERIMENTS_PATH) or {}
    experiments = experiment_config.get("experiments", [])
    if not experiments:
        st.info("Student experiment configuration is not available; results are Pending.")
    expected_experiment_ids = (
        {
            f"{item['student'].lower()}-{item['method'].lower().replace(' ', '-')}"
            for item in experiments
        }
        if isinstance(experiments, list)
        else set()
    )
    result_summaries = (
        load_student_result_summaries(
            STUDENT_RESULTS_SUMMARY_PATH,
            expected_experiment_ids,
        )
        if expected_experiment_ids
        else {}
    )
    results = []
    chart_rows = []
    completed_configs = []
    for experiment in experiments if isinstance(experiments, list) else []:
        student = experiment.get("student", "Unknown")
        method = experiment.get("method", "Unknown")
        experiment_id = f"{student.lower()}-{method.lower().replace(' ', '-')}"
        result_path = STUDENT_OUTPUTS_PATH / experiment_id / "result.json"
        payload = read_json(result_path)
        metrics = payload.get("test_metrics", {}) if payload else {}
        completed = valid_research_result(payload, result_path, experiment_id)
        summary = result_summaries.get(experiment_id) if not completed else None
        metrics = metrics if completed else summary or {}
        if completed and payload is not None:
            chart_rows.append(
                {
                    "Experiment": f"{student} {method}",
                    "Accuracy": metric_value(metrics, "accuracy"),
                    "Macro-F1": metric_value(metrics, "macro_f1"),
                }
            )
            completed_configs.append((experiment_id, payload["training_config"]))
        elif summary is not None:
            chart_rows.append(
                {
                    "Experiment": f"{student} {method}",
                    "Accuracy": metric_value(metrics, "accuracy"),
                    "Macro-F1": metric_value(metrics, "macro_f1"),
                }
            )
        results.append(
            {
                "Student": student,
                "Training method": method,
                "Accuracy": metric_value(metrics, "accuracy"),
                "Macro precision": metric_value(metrics, "macro_precision"),
                "Macro recall": metric_value(metrics, "macro_recall"),
                "Macro-F1": metric_value(metrics, "macro_f1"),
                "Parameters": payload.get(
                    "parameter_count",
                    summary["parameter_count"]
                    if summary is not None
                    else parameter_counts.get(student, "Pending"),
                )
                if completed
                else (
                    summary["parameter_count"]
                    if summary is not None
                    else parameter_counts.get(student, "Pending")
                ),
                "Checkpoint size (MiB)": round(
                    payload.get("checkpoint_size_bytes", 0) / (1024 * 1024), 2
                )
                if completed
                else (
                    round(summary["checkpoint_size_mib"], 2)
                    if summary is not None
                    else "Pending"
                ),
                "Training duration (s)": round(
                    payload.get("training_duration_seconds", 0), 2
                )
                if completed
                else ("Not included" if summary is not None else "Pending"),
                "Best epoch": payload.get(
                    "best_epoch",
                    summary["best_epoch"] if summary is not None else "Pending",
                )
                if completed
                else (
                    summary["best_epoch"] if summary is not None else "Pending"
                ),
                "Experiment status": (
                    "Completed"
                    if completed
                    else (
                        "Summary available; artifacts excluded"
                        if summary is not None
                        else "Pending"
                    )
                ),
            }
        )
    if results:
        st.dataframe(
            results,
            hide_index=True,
            width="stretch",
            alt="Saved metrics, parameter counts, sizes, and completion status for student experiments",
        )

    completed_count = sum(
        result["Experiment status"] == "Completed" for result in results
    )
    summary_count = sum(
        result["Experiment status"] == "Summary available; artifacts excluded"
        for result in results
    )
    st.caption(
        f"{completed_count} of {len(results)} configured experiments have "
        "local result and checkpoint artifacts."
    )
    if summary_count:
        st.caption(
            f"{summary_count} additional results are shown from the included "
            "aggregate CSV; their per-run artifacts are excluded."
        )
    if chart_rows:
        st.subheader("Saved SciBERT research results")
        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis", "valueFormatter": "percent"},
                "legend": {"bottom": 0},
                "dataset": {"source": chart_rows},
                "xAxis": {"type": "category", "name": "Experiment"},
                "yAxis": {"type": "value", "min": 0, "max": 1},
                "series": [
                    {"type": "bar", "name": "Accuracy", "encode": {"x": "Experiment", "y": "Accuracy"}},
                    {"type": "bar", "name": "Macro-F1", "encode": {"x": "Experiment", "y": "Macro-F1"}},
                ],
                "dataZoom": [{"type": "inside"}, {"type": "slider"}],
            },
            alt="Accuracy and Macro-F1 for all completed S2, S4, and S6 SciBERT student experiments",
        )
        for experiment_id, config in completed_configs:
            with st.expander(f"{experiment_id} training configuration"):
                st.json(config)
    else:
        st.info(
            "No valid completed SciBERT result/checkpoint pairs or complete "
            "aggregate result summary are available; results remain Pending."
        )

    st.subheader("CPU demonstration (separate from SciBERT research)")
    if cpu_demo_results is None:
        st.info(
            "The CPU demonstration has not been completed. Run "
            "`python scripts/run_cpu_demo.py` after preparing SciCite."
        )
    else:
        st.caption(
            "This is a lightweight hashed-text teacher/student demonstration, "
            "not an S2, S4, or S6 SciBERT research result."
        )
        if not (CPU_DEMO_OUTPUTS_PATH / "student" / "model.pt").is_file():
            st.caption(
                "The saved evaluation summary is available, but the CPU-demo "
                "checkpoint files are excluded from the source snapshot."
            )
        demo_rows = []
        demo_chart_rows = []
        for role, display_name in (
            ("teacher", "CPU demo teacher"),
            ("student", "CPU demo student"),
        ):
            model_result = cpu_demo_results[role]
            metrics = model_result["test_metrics"]
            demo_rows.append(
                {
                    "Model": display_name,
                    "Accuracy": metrics["accuracy"],
                    "Macro precision": metrics["macro_precision"],
                    "Macro recall": metrics["macro_recall"],
                    "Macro-F1": metrics["macro_f1"],
                    "Parameters": model_result["parameter_count"],
                    "Checkpoint size (MiB)": round(
                        model_result["checkpoint_size_bytes"] / (1024 * 1024), 2
                    ),
                    "Training duration (s)": round(
                        cpu_demo_results["training_duration_seconds"][role], 2
                    ),
                    "Best epoch": model_result["best_epoch"],
                }
            )
            demo_chart_rows.append(
                {
                    "Model": display_name,
                    "Accuracy": metrics["accuracy"],
                    "Macro-F1": metrics["macro_f1"],
                }
            )
        st.dataframe(
            demo_rows,
            hide_index=True,
            width="stretch",
            alt="Separate lightweight CPU demo teacher and student evaluation results",
        )
        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis", "valueFormatter": "percent"},
                "legend": {"bottom": 0},
                "dataset": {"source": demo_chart_rows},
                "xAxis": {"type": "category", "name": "Model"},
                "yAxis": {"type": "value", "min": 0, "max": 1},
                "series": [
                    {"type": "bar", "name": "Accuracy", "encode": {"x": "Model", "y": "Accuracy"}},
                    {"type": "bar", "name": "Macro-F1", "encode": {"x": "Model", "y": "Macro-F1"}},
                ],
            },
            alt="CPU demo teacher and student accuracy and Macro-F1, clearly separate from SciBERT research",
        )
        with st.expander("CPU demonstration training configuration"):
            st.json(cpu_demo_results["training_config"])
        with st.expander("CPU demonstration student per-class results"):
            st.json(cpu_demo_results["student"]["test_metrics"])

    st.subheader("Teacher reference")
    teacher_parameters = parameter_counts.get("Teacher", "Pending")
    st.write(
        {
            "Teacher": "SciBERT sequence classifier",
            "Parameters": teacher_parameters,
            "Student layer mappings": {
                "S2": "[0, 11]",
                "S4": "[0, 4, 7, 11]",
                "S6": "[0, 2, 4, 7, 9, 11]",
            },
        }
    )
    st.info(
        "Research test metrics are shown only for experiments with valid saved "
        "checkpoints and completed result files; unfinished runs remain Pending."
    )


def render_predictor(
    teacher_config: dict[str, Any],
    cpu_demo_results: dict[str, Any] | None,
) -> None:
    st.title("Citation Intent Predictor")
    st.write(
        "Predict citation intent with the actual trained S6-Feature-KD student "
        "checkpoint on CPU. The model is loaded only from "
        "`models/s6-feature-kd/`; no other checkpoint is substituted."
    )
    sys.path.insert(0, str(PROJECT_ROOT / "src"))
    from distillation_intent_classification.trained_predictor import (
        missing_checkpoint_files,
    )

    missing_files = missing_checkpoint_files(S6_FEATURE_KD_CHECKPOINT_PATH)
    if missing_files:
        st.warning(
            "The S6-Feature-KD predictor cannot load until its local checkpoint "
            "files are present."
        )
        st.caption(
            f"Expected directory: `{display_path(S6_FEATURE_KD_CHECKPOINT_PATH)}`"
        )
        st.write(
            "Missing required files: "
            + ", ".join(f"`{name}`" for name in missing_files)
        )
        st.caption(
            "Restore the missing files from the trained S6 checkpoint export. "
            "The app will not download or replace them with another tokenizer/model."
        )

    model_options = ["S6-Feature-KD research checkpoint"]
    demo_checkpoint = CPU_DEMO_OUTPUTS_PATH / "student" / "model.pt"
    demo_available = cpu_demo_results is not None and demo_checkpoint.is_file()
    if demo_available:
        model_options.append(
            "CPU demonstration student (separate; not the research model)"
        )
    selected_model = st.selectbox("Prediction model", model_options)
    if selected_model.startswith("CPU demonstration"):
        st.caption(
            "This is the separate lightweight hashed-text demonstration model, "
            "not the S6 SciBERT research checkpoint."
        )
    else:
        st.caption(
            "Research checkpoint: `models/s6-feature-kd/` "
            "(SciBERT tokenizer; CPU inference)."
        )

    sentence = st.text_area(
        "Citation sentence",
        placeholder="For example: We compare our results with the method proposed by ...",
        height=140,
    )
    if st.button("Predict intent", type="primary"):
        if not sentence.strip():
            st.warning("Enter a non-empty citation sentence first.")
            return
        try:
            with st.spinner("Loading the local model and predicting..."):
                if selected_model.startswith("CPU demonstration"):
                    model, config, predict = load_local_cpu_demo(
                        str(demo_checkpoint)
                    )
                    prediction = predict(model, config, sentence)
                    probabilities = [
                        prediction["probabilities"][name]
                        for name in (
                            "Method",
                            "Background",
                            "Result comparison",
                        )
                    ]
                    prediction_label = prediction["predicted_label"]
                    model_path = demo_checkpoint
                else:
                    tokenizer, model = load_s6_feature_kd_model(
                        str(S6_FEATURE_KD_CHECKPOINT_PATH)
                    )
                    sys.path.insert(0, str(PROJECT_ROOT / "src"))
                    from distillation_intent_classification.trained_predictor import (
                        predict_s6_feature_kd,
                    )

                    prediction = predict_s6_feature_kd(
                        sentence,
                        tokenizer,
                        model,
                    )
                    probabilities = [
                        prediction["probabilities"][item["display_name"]]
                        for item in teacher_config["classes"]
                    ]
                    prediction_label = prediction["predicted_label"]
                    model_path = S6_FEATURE_KD_CHECKPOINT_PATH
        except (
            FileNotFoundError,
            ImportError,
            OSError,
            RuntimeError,
            ValueError,
            KeyError,
        ) as error:
            st.error(
                "The selected local model could not be loaded or used for "
                "prediction. "
                f"Details: {error}"
            )
            return

        class_names = [
            item["display_name"]
            for item in sorted(
                teacher_config["classes"],
                key=lambda item: item["id"],
            )
        ]
        if len(probabilities) != len(class_names):
            st.error(
                "The checkpoint output does not match the project's three-class "
                "label configuration."
            )
            return
        st.caption(
            f"Model currently used: **{selected_model}** "
            f"(`{display_path(model_path)}`)."
        )
        st.success(
            f"Predicted intent: **{prediction_label}** "
            f"({max(probabilities):.1%} model probability)"
        )
        probability_rows = [
            {"Intent": class_names[index], "Probability": probabilities[index]}
            for index in range(len(class_names))
        ]
        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis", "valueFormatter": "percent"},
                "dataset": {"source": probability_rows},
                "xAxis": {"type": "category", "name": "Intent"},
                "yAxis": {"type": "value", "min": 0, "max": 1},
                "series": [
                    {
                        "type": "bar",
                        "name": "Probability",
                        "encode": {"x": "Intent", "y": "Probability"},
                    }
                ],
            },
            alt="S6-Feature-KD model probability for each citation intent",
        )
        st.dataframe(
            probability_rows,
            hide_index=True,
            width="stretch",
            alt="S6-Feature-KD probability for each citation intent",
        )
    with st.expander("What do the intent labels mean?"):
        st.markdown(
            "- **Method**: refers to a method, tool, or approach.\n"
            "- **Background**: provides context or prior background.\n"
            "- **Result comparison**: compares findings, results, or conclusions."
        )


def render_about(
    teacher_config: dict[str, Any],
    data_config: dict[str, Any],
) -> None:
    st.title("About / Methodology")
    st.write(
        "The project studies whether a compact student can learn citation "
        "intent from a larger SciBERT teacher, using the SciCite three-class "
        "classification task."
    )

    st.subheader("Research architecture")
    st.markdown(
        f"- **Teacher:** `{teacher_config['model_repository']}`, with "
        "12 Transformer encoder layers, 768 hidden dimensions, and three "
        "classification outputs.\n"
        "- **Students:** S2, S4, and S6 retain 2, 4, and 6 encoder layers. "
        "Their documented teacher layer mappings are `[0, 11]`, "
        "`[0, 4, 7, 11]`, and `[0, 2, 4, 7, 9, 11]` respectively.\n"
        "- **Dataset:** `allenai/scicite` (default configuration), with "
        "Method = 0, Background = 1, and Result comparison = 2."
    )
    st.write(
        {
            "Training methods": [
                "Cross-entropy (CE)",
                "Soft knowledge distillation",
                "Feature-based knowledge distillation",
                "Augmentation-assisted knowledge distillation",
            ],
            "Soft KD objective": "(1 - alpha) * CE + alpha * T^2 * KL",
            "Soft KD initial values": "temperature T = 3; alpha = 0.7",
            "Feature KD objective": "CE + beta * FeatureLoss (initial beta = 0.5)",
            "Dataset maximum sequence length": data_config["max_sequence_length"],
        }
    )
    st.caption(
        "Research checkpoints are selected using validation Macro-F1. Test "
        "labels are reserved for final evaluation and are never training targets."
    )

    st.subheader("Two execution modes")
    st.markdown(
        "**Local CPU demonstration:** a small hashed-text teacher and a "
        "smaller student trained locally. Training-only teacher logits provide "
        "the soft targets. This is a genuine, reproducible distillation demo, "
        "but is not SciBERT and is not one of the S2/S4/S6 experiments.\n\n"
        "**SciBERT research mode:** the 12 configured student experiments use "
        "the research architecture, a verified training-only teacher cache, "
        "and a CUDA GPU. The research commands stop rather than silently "
        "running the expensive SciBERT training on CPU.\n\n"
        "**S6-Feature-KD inference:** the Citation Intent Predictor loads the "
        "trained local checkpoint from `models/s6-feature-kd/` and runs on CPU. "
        "The separate CPU demonstration is never used as a fallback."
    )
    st.code(
        "python scripts/inspect_scicite.py\n"
        "python scripts/run_cpu_demo.py\n"
        "python -m streamlit run app.py",
        language="powershell",
    )
    st.caption(
        "Repository-generated results are displayed only when saved result "
        "files and required checkpoints pass validation. The S6-Feature-KD "
        "research result and checkpoint are verified against local artifacts."
    )


def main() -> None:
    st.set_page_config(
        page_title="Citation Intent Classification",
        layout="wide",
    )
    try:
        data_config = read_json(DATA_CONFIG_PATH)
        teacher_config = read_json(TEACHER_CONFIG_PATH)
        if data_config is None or teacher_config is None:
            raise FileNotFoundError("Required project configuration is missing.")
        dataset_statistics = load_dataset_statistics()
        teacher_metrics, metric_source = load_teacher_metrics(teacher_config)
        training_history, history_source = load_training_history(teacher_config)
        checkpoints = discover_checkpoints(teacher_config)
        cpu_demo_results = load_cpu_demo_results()
        s6_checkpoint_available = all(
            (S6_FEATURE_KD_CHECKPOINT_PATH / filename).is_file()
            for filename in (
                "config.json",
                "model.safetensors",
                "tokenizer.json",
                "tokenizer_config.json",
            )
        )
    except (OSError, ValueError, KeyError) as error:
        st.error(f"Could not load project information: {error}")
        st.stop()

    st.sidebar.title("Project Dashboard")
    page = st.sidebar.radio(
        "Choose a page",
        (
            "Home",
            "Dataset Overview",
            "Teacher Results",
            "Student Model Comparison",
            "Citation Intent Predictor",
            "About / Methodology",
        ),
    )
    st.sidebar.caption("Knowledge Distillation for Citation-Intent Classification")

    if page == "Home":
        render_home(
            data_config,
            teacher_config,
            dataset_statistics,
            teacher_metrics,
            metric_source,
            checkpoints,
            cpu_demo_results,
            s6_checkpoint_available,
        )
    elif page == "Dataset Overview":
        render_dataset_overview(
            data_config,
            teacher_config,
            dataset_statistics,
        )
    elif page == "Teacher Results":
        render_teacher_results(
            teacher_config,
            teacher_metrics,
            metric_source,
            training_history,
            history_source,
            checkpoints,
        )
    elif page == "Student Model Comparison":
        render_student_comparison(cpu_demo_results)
    elif page == "Citation Intent Predictor":
        render_predictor(
            teacher_config,
            cpu_demo_results,
        )
    else:
        render_about(teacher_config, data_config)


if __name__ == "__main__":
    main()
