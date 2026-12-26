# An Empirical Study of Knowledge Distillation Strategies for Efficient Scientific Citation-Intent Classification

Classify academic citation sentences as **Method**, **Background**, or
**Result comparison** using SciCite and knowledge distillation.

This project has two separate execution modes:

1. **Local CPU demonstration** — trains a small hashed-text teacher and a
   smaller student on SciCite. The student learns from both ground-truth
   labels and teacher logits. This demonstrates distillation; it is **not**
   the SciBERT research experiment.
2. **SciBERT research mode** — trains the documented S2, S4, and S6 students
   using CE, Soft KD, Feature KD, or Augmentation KD. It requires a CUDA GPU,
   the local fine-tuned SciBERT teacher, and the verified train-only teacher
   cache. It refuses to start research training on CPU.

The full local workspace contains 12 completed experiment result/checkpoint
pairs. The GitHub source snapshot retains aggregate research summaries but
omits per-run artifacts; its interactive experiment tracker displays the
saved metrics while identifying those runs as summaries without local
checkpoints.

## Research problem, motivation, and objectives

Citation intent classification identifies whether a citation sentence describes
a method, provides background, or compares results. This project tests whether
reduced-depth SciBERT students can retain the fine-tuned SciBERT teacher's
performance on SciCite. The motivation is to reduce the resource cost of
scientific-text classification while preserving useful intent signals. The
objectives are to compare supervised cross-entropy with three distillation
variants and report classification quality and model size. No
statistical-significance claim is made.

## Requirements

- Windows 10/11 and Python 3.11
- VS Code with the Python extension
- Internet access for the first SciCite/tokenizer download
- A CUDA-capable GPU and research artifacts only for SciBERT research mode

The CPU demo and dashboard do not require Google Colab or Google Drive.
All dependencies are free and open source.

## Install and launch in VS Code

Clone the GitHub repository using its HTTPS URL, open the cloned project root
in VS Code, and in **Terminal → New Terminal** (PowerShell) run:

```powershell
py -3.11 --version
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The dashboard opens in your browser, usually at `http://localhost:8501`.
It does not train models automatically.

### Project dependencies

`requirements.txt` pins the existing PyTorch, Transformers, Datasets, and
verified Streamlit versions. Do not install a different PyTorch build unless
your environment requires it. The Colab workflow is optional; do not install
this project's requirements into Colab because the PyTorch pin may replace
its CUDA-enabled build.

## Dataset preparation

The repository expects the official `allenai/scicite` dataset, default
configuration, and the pinned SciBERT tokenizer. The processed splits are
cached locally at `data/processed/scicite_tokenized/`; Hugging Face also
maintains its own download cache, so repeated preparation does not repeatedly
download the source data.

If the processed dataset is missing, from the project root run:

```powershell
python scripts/inspect_scicite.py
```

This free Hugging Face Datasets workflow downloads the pinned dataset and
tokenizer, checks the text and labels, preserves the official splits, writes
the processed DatasetDict and preparation manifest, and saves
`outputs/dataset_statistics.json`. It does not silently drop invalid rows.
First-time preparation requires internet access.

The pinned revision currently contains:

| Split | Examples |
|---|---:|
| Train | 8,194 |
| Validation | 916 |
| Test | 1,859 |

These are validated against the pinned preparation configuration; actual
split lengths and class counts are also recorded in the dataset statistics.
Label IDs are **Method = 0**, **Background = 1**, and
**Result comparison = 2**.

## Run the lightweight CPU demonstration

Once the dataset is prepared, run:

```powershell
python scripts/run_cpu_demo.py
```

For a quick smoke test with fewer epochs:

```powershell
python scripts/run_cpu_demo.py --epochs 1 --batch-size 128
```

The demonstration trains a CPU teacher on the SciCite training split, selects
its checkpoint using validation Macro-F1, generates teacher logits for
**training examples only**, and trains a smaller student with the configured
hard-label and soft-label KD loss. The test split is used only for the final
evaluation after checkpoint selection. It saves:

- `outputs/cpu_demo/teacher/` and `outputs/cpu_demo/student/` checkpoints
- `outputs/cpu_demo/history.json`
- `outputs/cpu_demo/results.json` and `outputs/cpu_demo/metrics.csv`
- `outputs/cpu_demo/teacher_train_logits.pt` with train-only targets

The dashboard identifies these outputs as **CPU demonstration results**, not
SciBERT research results. It does not claim these small models are equivalent
to the BERT-based S2/S4/S6 students.

The full local workspace contains all 12 completed S6/S4/S2 SciBERT
experiments with saved `result.json` files and validated checkpoints.
S6-Feature-KD is the best recorded student with test accuracy **0.864443**, macro precision
**0.867378**, macro recall **0.843452**, test Macro-F1 **0.853940**, and
**67,098,627** parameters. The export at
`models/s6-feature-kd/` is used directly for CPU prediction and is separate
from the lightweight CPU demo. The saved result checkpoint size is
approximately 256.66 MiB.

The GitHub source snapshot intentionally excludes raw student result JSONs and
checkpoints. Their verified aggregate results are retained in the README and
the CSV/figure files under `outputs/final_research_results/`. A fresh clone's
interactive student table will show experiments as Pending until the matching
per-run artifacts are supplied separately.

If a dataset split is missing, the command prints the required preparation
command. To change the input/output directories:

```powershell
python scripts/run_cpu_demo.py --dataset-dir "data\processed\scicite_tokenized" --output-dir "outputs\cpu_demo"
```

## Dashboard and predictions

Start the app from the project root:

```powershell
python -m streamlit run app.py
```

Pages include:

- **Home** — objective, workflow, dataset summary, and execution-mode status.
- **Dataset Overview** — split sizes, class distribution, sample sentences,
  label descriptions, and saved data-quality checks.
- **Teacher Results** — the recorded SciBERT teacher baseline, including its
  metrics, confusion matrix, and per-class scores. The record is clearly
  identified as documented baseline data when no generated metrics file is
  available.
- **Student Model Comparison** — all 12 actual completed research results and
  the CPU demo are reported separately. When per-run files are absent, the
  page validates and displays the included aggregate CSV without claiming the
  omitted checkpoints are locally available.
- **Citation Intent Predictor** — uses the trained S6-Feature-KD checkpoint at
  `models/s6-feature-kd/` by default, loading its local SciBERT tokenizer and
  safetensors weights for CPU inference. It does not download or silently
  substitute another checkpoint. The lightweight CPU demonstration may be
  selected separately when its trained demo checkpoint is available; it is
  clearly identified as a demo, not the research model.
- **About / Methodology** — describes the data, model designs, losses,
  evaluation, and the distinction between demonstration and research modes.

No Streamlit application screenshots are present in the project files. The
available PNG/PDF images under `outputs/final_research_results/` are research
figures, not screenshots of the application.

The three labels mean:

- **Method** — the citation refers to a method, tool, or approach.
- **Background** — the citation provides context or prior background.
- **Result comparison** — the citation compares findings or results.

The S6 predictor requires `config.json`, `model.safetensors`, `tokenizer.json`,
and `tokenizer_config.json` inside `models/s6-feature-kd/`. If any are missing
or the local tokenizer vocabulary is incompatible with the model config, the
predictor reports the issue instead of downloading or substituting files.

## SciBERT research mode

Research configurations are in `configs/student_experiments.json`. The
12 documented combinations are S2/S4/S6 crossed with CE, Soft KD, Feature KD,
and Augmentation KD. Student layer initializations remain:

- S2: `[0, 11]`
- S4: `[0, 4, 7, 11]`
- S6: `[0, 2, 4, 7, 9, 11]`

The fine-tuned teacher is `allenai/scibert_scivocab_uncased`, with 12 encoder
layers, hidden size 768, 12 attention heads, intermediate size 3,072, and
vocabulary size 31,090. Its selected checkpoint is from epoch 2. All students
retain the teacher's hidden size, attention heads, feed-forward dimension,
SciBERT embeddings, pooler, and three-class head. The number of encoder layers
is reduced:

| Model | Encoder layers | Teacher layers copied | Parameters |
|---|---:|---|---:|
| S2 | 2 | `[0, 11]` | 38,747,139 |
| S4 | 4 | `[0, 4, 7, 11]` | 52,922,883 |
| S6 | 6 | `[0, 2, 4, 7, 9, 11]` | 67,098,627 |

The four compared training strategies are:

| Strategy | Training objective |
|---|---|
| CE | Supervised cross-entropy on SciCite labels. |
| Soft KD | `(1 - alpha) * CE + alpha * T^2 * KL`, with temperature `T = 3` and KD weight `alpha = 0.7`. |
| Feature KD | Cross-entropy plus `beta = 0.5` times the attention-mask-weighted mean squared error between mapped teacher/student hidden states. |
| Augmentation KD | Soft KD on original training examples plus reproducible outer-whitespace variants; variants are used only when the pinned tokenizer produces identical inputs, and reuse the original train-only teacher logits. |

The main research configuration uses seed 42, five epochs, batch size 8,
evaluation batch size 16, gradient accumulation 2 (effective batch size 16),
AdamW learning rate `2e-5`, weight decay `0.01`, warmup ratio `0.1`,
maximum gradient norm `1.0`, mixed precision, and best-validation-Macro-F1
checkpoint selection. The full configuration is in
`configs/student_experiments.json`.

Research mode needs:

1. A verified local fine-tuned SciBERT checkpoint, normally
   `artifacts/teacher/best_model/`.
2. The completed training-only teacher cache, normally
   `data/caches/teacher_train/`, containing `manifest.json` and `shards/`.
3. A CUDA-enabled PyTorch runtime and available GPU memory.

The local fine-tuned teacher checkpoint is available at
`teacher_outputs/artifacts/best_model/`; a large teacher-output cache is not
included. The selected-layer hidden-state cache is approximately 9.7 GB and is
intentionally excluded. Cache generation is a separate, explicit step and is
restricted to training data. If you already have the cache, verify it without
regenerating outputs:

```powershell
python scripts/cache_teacher_outputs.py --verify-only --output-dir "data\caches\teacher_train"
```

Run one research experiment:

```powershell
python scripts/run_student_experiment.py --experiment s2-soft-kd --teacher-checkpoint "artifacts\teacher\best_model"
```

Run the configured 12 experiments sequentially:

```powershell
python scripts/run_all_experiments.py --teacher-checkpoint "artifacts\teacher\best_model"
```

The scripts stop if CUDA is unavailable; they will not silently start expensive
SciBERT training on CPU. Existing valid completed results are skipped,
incomplete runs can resume, and `--rerun` archives existing results before
restarting. Outputs are saved under
`outputs/students/<experiment-id>/`. Validation Macro-F1 selects the
checkpoint; test data is evaluated only after selection.

Example GPU-run overrides:

```powershell
python scripts/run_student_experiment.py --experiment s2-soft-kd --teacher-checkpoint "artifacts\teacher\best_model" --epochs 2 --batch-size 4 --gradient-accumulation-steps 2
```

## Teacher baseline record

The documented baseline record reports the completed SciBERT teacher baseline
(best checkpoint: epoch 2):

- Test accuracy: **0.868747**
- Test Macro-F1: **0.855872**
- Result comparison F1: **0.817241**

These are teacher metrics, not student results. The checked-in baseline
document contains the per-class metrics and confusion matrix. The raw teacher
metrics file and checkpoint are not included in the GitHub source snapshot;
the training history summary is included separately. The lightweight CPU demo
has its own results, distinct from SciBERT.

## Research results

The saved teacher test results are accuracy **0.868747**, macro precision
**0.843714**, macro recall **0.875234**, and Macro-F1 **0.855872**. Validation
Macro-F1 selected epoch **2**. S6-Feature-KD is the strongest recorded student
by test Macro-F1 (0.853940); it has 67,098,627 parameters. The table shows
the saved test results for all twelve configurations:

| Student | Method | Test accuracy | Test Macro-F1 |
|---|---|---:|---:|
| S2 | CE | 0.832706 | 0.812624 |
| S2 | Soft KD | 0.847230 | 0.830324 |
| S2 | Feature KD | 0.837547 | 0.818818 |
| S2 | Augmentation KD | 0.842388 | 0.824938 |
| S4 | CE | 0.846692 | 0.829806 |
| S4 | Soft KD | 0.852609 | 0.837334 |
| S4 | Feature KD | 0.849919 | 0.834959 |
| S4 | Augmentation KD | 0.841313 | 0.825031 |
| S6 | CE | 0.859602 | 0.846568 |
| S6 | Soft KD | 0.846692 | 0.829043 |
| S6 | Feature KD | 0.864443 | 0.853940 |
| S6 | Augmentation KD | 0.844002 | 0.828662 |

These values were verified against the local saved result JSON files and are
preserved in the included CSV/figure summaries; they are not estimated from
figures. All research experiments use one training seed (42). The study does
not make statistical-significance claims or provide multi-seed confidence
intervals. Augmentation KD uses verified surrounding-whitespace changes;
formatting robustness testing was limited to whitespace-only changes.
Inference latency and throughput data for the SciBERT teacher/students are
unavailable. The saved CPU demo benchmark is a different lightweight model
and is not evidence about SciBERT inference performance.

### Student checkpoint-size comparison

The following sizes are from the saved experiment checkpoint-size summaries;
exact values for each of the 12 runs are in
`outputs/final_research_results/student_model_size_comparison.csv`.

| Student architecture | Parameters | Checkpoint size (MiB, approx.) |
|---|---:|---:|
| S2 | 38,747,139 | 148.50 |
| S4 | 52,922,883 | 202.58 |
| S6 | 67,098,627 | 256.66 |

## Evaluation outputs

The project reports accuracy, macro precision/recall/F1, per-class
precision/recall/F1, and confusion matrices. CPU-demo results also report
parameter count, checkpoint size, CPU inference median/P95 latency, and
throughput. The only saved latency/throughput measurements are for the
lightweight CPU demonstration (batch size 1, 5 warm-up runs, 50 measured runs);
they are not SciBERT research measurements:

| CPU demonstration model | Median latency (ms) | P95 latency (ms) | Throughput (examples/s) |
|---|---:|---:|---:|
| Hashed-text teacher | 0.1782 | 0.1971 | 5,610.10 |
| Hashed-text student | 0.1703 | 0.1936 | 5,871.99 |

Safe summary CSVs and figures are included; local per-run JSON, checkpoint,
and cache artifacts are not.

## References and citations

- Cohan, A., Ammar, W., van Zuylen, M., & Cady, F. (2019). *Structural
  Scaffolds for Citation Intent Classification in Scientific Publications.*
  NAACL-HLT 2019. https://doi.org/10.18653/v1/N19-1361
- Beltagy, I., Lo, K., & Cohan, A. (2019). *SciBERT: A Pretrained Language
  Model for Scientific Text.* EMNLP-IJCNLP 2019.
  https://doi.org/10.18653/v1/D19-1371
- Hinton, G., Vinyals, O., & Dean, J. (2015). *Distilling the Knowledge in a
  Neural Network.* arXiv:1503.02531.
- Romero, A., et al. (2015). *FitNets: Hints for Thin Deep Nets.*
  arXiv:1412.6550.

## Project layout

```text
configs/                 Dataset, teacher, cache, and student experiment settings
docs/                    Teacher baseline and experiment methodology
models/s6-feature-kd/    Model config and tokenizer only; weights are separate
outputs/cpu_demo/        Small JSON/CSV summaries only; .pt files are excluded
outputs/dataset_statistics.json
outputs/teacher_training_history.json
outputs/final_research_results/
                          Research figures and result CSV tables
scripts/                 Dataset preparation, training, and cache commands
src/distillation_intent_classification/
                          Dataset, teacher/student, cache, and demo modules
tests/                   Unit tests using synthetic models/data
app.py                   Local Streamlit dashboard
requirements.txt         Python dependencies
```

The source snapshot does not contain `data/`, `teacher_outputs/`,
`outputs/students/`, model weights, tokenized data, or training caches. The
dataset can be prepared with `python scripts/inspect_scicite.py`. Research
figures/CSV summaries, the dataset-statistics summary, teacher training
history, and small CPU-demo JSON/CSV summaries are retained. The CPU demo is
not SciBERT and its `.pt` checkpoints are excluded.

Generate publication figures and CSV tables from the saved JSON results:

```powershell
python scripts/generate_final_research_results.py
```

The outputs are written to `outputs/final_research_results/`. The script does
not train or modify any model checkpoint. Regeneration requires the local
per-experiment result JSONs, `teacher_outputs/metrics.json`, and completed
CPU-demo results; these raw files are intentionally not included in the
GitHub source snapshot. The included CSV/figure files are the validated
summaries from the existing experiments.

The CSV source tables were cross-checked against the local experiment JSON
files. `outputs/final_research_results/` contains the student Macro-F1
comparison, teacher/student comparison, parameter comparison and model-size
table, plus a separately labeled CPU-demo benchmark. No SciBERT inference
latency or throughput measurements are available.

## Tests

Run the test suite from the project root:

```powershell
python -m unittest discover -s tests -v
```

Tests use small synthetic data/models and do not start SciBERT research
training.

## GitHub source snapshot and separate artifacts

This project is being prepared for source control only. These instructions do
not create a remote, commit, push, or publish anything. The intended repository
contains the app and Python source, tests, configuration, documentation,
small safe result summaries, and research CSVs/figures. It excludes local
absolute-path-bearing run JSONs, checkpoints, model weights, caches, virtual
environments, and the processed tokenized dataset.

The real S6-Feature-KD predictor requires the matching `model.safetensors` in
`models/s6-feature-kd/`. The source snapshot keeps the model config and
tokenizer metadata, but not the weights. Obtain the exact trained weight file
from the project owner using a private transfer method you trust, then place
it at `models/s6-feature-kd/model.safetensors`. No public model download URL
or credential-based fetch is configured. The predictor reports a missing
checkpoint rather than substituting the CPU demo.

The 12 student checkpoints, teacher checkpoint, and separate S6 predictor
weights total approximately **3.04 GiB** locally. Fourteen individual
Safetensors weight files exceed GitHub's normal 100 MiB per-file limit. They
are intentionally excluded; no Git LFS configuration is included. LFS would
require separate storage and bandwidth quota planning for repeated versions
of these multi-gigabyte artifacts. Do not add weights to Git or LFS without
reviewing costs, access, and retention.

The included result CSVs/figures summarize the completed experiments without
including raw result JSONs, which contain machine-specific paths. In a fresh
clone, the dashboard can start; Home uses the included dataset summary,
Teacher Results reads the checked-in baseline document, and Student Model
Comparison displays all 12 metrics from the validated aggregate CSV while
marking per-run artifacts as excluded. The real predictor needs the S6 weight
file. CPU-demo evaluation summaries are displayed, but inference needs its
omitted `.pt` artifacts; the demo can be regenerated with the documented
dataset-preparation and demo commands, and is not SciBERT.

Before pushing, review the proposed file list and confirm no private artifacts
are staged. The local Git repository has no remote or commits; creating a
GitHub repository and pushing are manual actions for the owner.

## Troubleshooting

- **`ModuleNotFoundError`** — activate the project virtual environment and run
  `python -m pip install -r requirements.txt`.
- **Dataset missing** — run `python scripts/inspect_scicite.py` with internet
  access, then rerun the CPU demo.
- **Research mode says CUDA is unavailable** — use the CPU demonstration
  locally, or run the research command on a CUDA-enabled machine with the
  required teacher checkpoint and verified cache.
- **Research checkpoint/cache missing** — the dashboard can still display
  saved aggregate metrics, but local training or per-run verification requires
  the actual artifacts; the project does not fabricate results.
- **Streamlit command not found** — activate `.venv` and run
  `python -m streamlit run app.py`.

## Limitations

The CPU demo intentionally uses a tiny hashed bag-of-words model rather than
SciBERT and demonstrates the mechanics of soft-label distillation only. Its
scores should not be compared as if it were one of the 12 research runs.
Additional SciBERT retraining or research benchmarking requires the actual
local teacher, train-only cache, and suitable CUDA GPU. No such retraining or
new benchmarking was performed for this validation; existing results are not
fabricated or substituted for the missing benchmark data.

Only one research seed (42) was used; no statistical significance claim is
made. Formatting robustness tests were limited to whitespace-only changes.
SciBERT inference latency and throughput for the twelve experiments are
unavailable. The CPU demo benchmark is separate and must not be presented as a
SciBERT research measurement.

## Future enhancements

- Repeat the 12 research experiments across multiple seeds and report
  uncertainty or significance tests.
- Measure SciBERT teacher/student latency and throughput on documented,
  identical hardware and input settings.
- Evaluate additional meaning-preserving robustness transformations beyond
  the implemented whitespace-only training augmentation.
- Publish large model/cache artifacts through an explicitly reviewed,
  versioned artifact-hosting plan.
