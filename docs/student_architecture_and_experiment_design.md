# Student Architecture and Knowledge Distillation Experiment Design

## 1. Project Overview

**Project:** Knowledge Distillation for Citation-Intent Classification

The study investigates whether smaller Transformer models derived from a fine-tuned SciBERT teacher retain citation-intent classification performance while reducing model size and inference cost.

The project uses the SciCite dataset with three classes:

- Method
- Background
- Result comparison

The fine-tuned SciBERT model is the fixed teacher reference. Three smaller student models (S2, S4 and S6) are constructed by reducing the number of Transformer encoder layers while preserving the teacher's embedding dimensions and other architectural dimensions.

Four training regimes are compared:

1. Supervised Cross-Entropy (CE)
2. Soft-label Knowledge Distillation
3. Feature-based Knowledge Distillation
4. Augmentation-assisted Knowledge Distillation

The experiment will evaluate predictive quality, class-wise performance, model size, inference efficiency and robustness.

## 2. Fixed Teacher Model

The completed SciBERT teacher remained unchanged throughout the student experiments.

| Component | Configuration |
|---|---|
| Model | allenai/scibert_scivocab_uncased |
| Transformer layers | 12 |
| Hidden size | 768 |
| Attention heads | 12 |
| Intermediate size | 3,072 |
| Vocabulary size | 31,090 |
| Maximum sequence length | 128 |
| Classification classes | 3 |
| Best checkpoint | Epoch 2 |

The saved teacher checkpoint and tokenizer will be loaded from the verified Google Drive artifact.

The teacher will be loaded in evaluation mode and frozen during teacher-output generation.

## 3. Student Model Architecture

### 3.1 Shared architecture

All students will use:

- SciBERT tokenizer and vocabulary.
- Hidden size: 768.
- Attention heads: 12.
- Intermediate size: 3,072.
- Maximum sequence length: 128.
- Three-class classification head.
- The teacher's embedding weights as initialization.

The principal architectural difference between the students will be their number of Transformer encoder layers.

### 3.2 Student configurations

| Student | Encoder layers | Hidden size | Attention heads | Intermediate size |
|---|---:|---:|---:|---:|
| S2 | 2 | 768 | 12 | 3,072 |
| S4 | 4 | 768 | 12 | 3,072 |
| S6 | 6 | 768 | 12 | 3,072 |

### 3.3 Teacher-layer initialization

Teacher encoder layers are indexed from 0 to 11.

The following teacher layers initialize the corresponding student layers:

| Student | Selected teacher layers |
|---|---|
| S2 | 0, 11 |
| S4 | 0, 4, 7, 11 |
| S6 | 0, 2, 4, 7, 9, 11 |

The selected layers will be copied in order into the student encoder.

The following components will also be initialized from the teacher:

- Token embeddings.
- Position embeddings.
- Token-type embeddings.
- Embedding normalization and related embedding parameters.
- Classification head.
- Pooler, where applicable.

All student parameters will be trainable during student fine-tuning.

### 3.4 Verified model construction

Parameter counts were measured from the real SciBERT teacher and constructed student models:

| Model | Encoder layers | Parameters |
|---|---:|---:|
| Teacher | 12 | 109,920,771 |
| S2 | 2 | 38,747,139 |
| S4 | 4 | 52,922,883 |
| S6 | 6 | 67,098,627 |

All three real student models passed forward verification. Each produced finite logits with shape `(1, 3)`. The returned hidden-state counts were 3 for S2, 5 for S4 and 7 for S6; these counts include the embedding output followed by one output per encoder layer.

## 4. Dataset and Preprocessing

The official SciCite split memberships and existing preprocessing are preserved.

| Split | Examples |
|---|---:|
| Training | 8,194 |
| Validation | 916 |
| Test | 1,859 |
| Total | 10,969 |

Label mapping:

| Class | Label ID |
|---|---:|
| Method | 0 |
| Background | 1 |
| Result comparison | 2 |

Configuration:

- Dataset: allenai/scicite
- Dataset revision: 4c40e64d8eebd9c0a8f27bb630cfbaeffc01c941
- Tokenizer: allenai/scibert_scivocab_uncased
- Maximum sequence length: 128
- Random seed: 42

The same tokenized inputs will be used for the teacher and the original-text student experiments.

The test split will remain locked until final evaluation. Validation Macro-F1 will be used for checkpoint selection.

## 5. Teacher-Output Cache

Teacher outputs are generated before student training. The implementation is
`scripts/cache_teacher_outputs.py`; its settings are in
`configs/teacher_cache_config.json`.

### 5.1 Training logits cache

The training cache contains:

- Stable example IDs.
- Three raw teacher logits per example.
- Original labels, `input_ids`, `attention_mask` and (when present)
  `token_type_ids`.
- Training split identification.
- Teacher checkpoint fingerprint and model revision.
- Dataset and tokenizer revisions, preprocessing fingerprint and cache version.
- Selected teacher layers and their `hidden_states` tuple indices.
- Sequence length, seed, example count and stored tensor precisions.

Raw logits are stored as FP32 rather than temperature-softened probabilities so
that different temperatures can be evaluated without regenerating predictions.

### 5.2 Teacher hidden-state cache

For feature-based distillation, the frozen teacher generates hidden states for
the training examples.

Only the six selected teacher encoder outputs needed by S6 are cached:

0, 2, 4, 7, 9 and 11.

S2 and S4 will reuse the corresponding subsets.

The six selected hidden states are stored as FP16, with stable example IDs and
token-position alignment. Logits are stored as FP32. Inputs and labels are
preserved in integer tensors.

The cache is divided into shards of 64 examples by default and computed in
batches of 8. These values can be changed in the cache configuration. Each
shard is written atomically, checksum-recorded in `manifest.json`, and validated
for shape, dtype, labels, unique IDs and finite outputs. The manifest records
the exact source fingerprint, checkpoint fingerprint and configuration.
Completed shards are reused on restart only after their contents and checksums
are validated; incomplete or inconsistent cache data is rejected.

Hugging Face BERT `hidden_states` includes the embedding output at tuple index 0, followed by encoder-layer outputs at tuple indices 1–12. Teacher encoder layer numbers 0–11 therefore correspond to `hidden_states` tuple indices 1–12, not tuple indices 0–11. Cache generation and any cache retrieval code must preserve this distinction.

Cache generation reads only the `train` split and requires exactly 8,194
examples. Validation and test splits are checked against the processed-dataset
manifest but are never passed to the teacher or written to this cache.

The teacher checkpoint is loaded from a local directory with remote loading
disabled. The model runs in evaluation/inference mode, deterministic algorithms
are enabled, and its parameter values and original train/eval modes are left
unchanged. No teacher checkpoint files are written.

### 5.3 Cache storage consideration

The hidden-state payload is approximately 9.7 GB, before small logits, input,
label and metadata files. Ensure the destination Drive has sufficient free
space before running the script.

### 5.4 Colab cache generation and verification

The project checkout and processed dataset must be available in the Colab
runtime. Mount Drive to read the verified teacher checkpoint and store the
large cache. The existing project dependencies are PyTorch, Transformers and
Datasets; the cache implementation does not install packages.

```python
from google.colab import drive
drive.mount("/content/drive")
```

Set `TEACHER_CHECKPOINT` and `TEACHER_CACHE_DIR` to the artifact directories
available in your mounted Drive. Do not copy private artifact paths into
published documentation.

```python
!python scripts/cache_teacher_outputs.py --teacher-checkpoint "$TEACHER_CHECKPOINT" --output-dir "$TEACHER_CACHE_DIR"
```

The script loads `data/processed/scicite_tokenized` by default, checks its
preparation manifest and pinned revisions, generates/resumes the training
cache, and verifies the completed shards. To verify the saved cache separately:

```python
!python scripts/cache_teacher_outputs.py --verify-only --output-dir "$TEACHER_CACHE_DIR"
```

Run these commands from the project checkout root after setting the variables
to the mounted artifact directories. Cache generation is an explicit user-run
step; it is not performed by the implementation or test suite.

### 5.5 Data separation

- Training teacher outputs will be generated only for the training split.
- Validation examples will be used for student checkpoint selection.
- Test examples will not be used for student training or hyperparameter selection.
- No test teacher outputs will be included in the training cache.

## 6. Student Training Regimes

### 6.1 Regime A — Supervised Cross-Entropy

Each student is trained using original SciCite labels.

Loss:

L = L_CE

Purpose:

Establishes the baseline performance of each reduced-depth student without distillation.

### 6.2 Regime B — Soft-label Knowledge Distillation

The teacher's raw logits are converted into temperature-scaled probability distributions.

The student learns from both the true labels and teacher predictions.

Loss:

L = (1 - alpha) * L_CE + alpha * T² * L_KL

Configured values:

- Temperature T = 3.0
- KD weight alpha = 0.7
- CE weight = 0.3

The KL-divergence implementation will use numerically stable log-softmax and softmax operations.

The temperature-squared factor will be applied to the KL term.

### 6.3 Regime C — Feature-based Knowledge Distillation

The student learns to approximate selected internal teacher representations.

Teacher and student layers are matched using the same mapping defined in Section 3.3.

Because teacher and student hidden dimensions are both 768, no additional dimensional projection is required.

The feature loss:

- Compares corresponding hidden states.
- Excludes padded token positions using the attention mask.
- Normalizes the loss over valid tokens and hidden dimensions.
- Averages the selected layer losses.

Loss:

L = L_CE + beta * L_feature

Configured feature-loss weight:

beta = 0.5

Teacher hidden states are loaded from the verified cache. The teacher does not need to run during feature-based student training.

### 6.4 Regime D — Augmentation-assisted Knowledge Distillation

This regime combines soft-label distillation with validated, label-preserving
formatting perturbations.

All three student sizes participate. The implemented transformation surrounds
training text with extra whitespace. Each selected example is tokenized with
the pinned tokenizer and must produce exactly the same `input_ids`,
`attention_mask` and (when present) `token_type_ids` as its original form.
Only then is it duplicated in the training stream with its unchanged label and
the matching train-cache teacher logits. A transformation that changes tokens
is rejected rather than assigned the original label or teacher target. No
validation or test text is augmented, and no augmented teacher outputs are
generated during a student run.

Initial augmentation probability:

p = 0.5

Implemented transformation:

- Harmless surrounding-whitespace variations verified to preserve tokenization.

Augmented examples are generated reproducibly and recorded with their original
example IDs and transformation metadata. Since the verified tokenization is
identical, the original training-only cached teacher logits are reused. Future
transformations that change tokenization require a separate validated label
preservation procedure and matching teacher targets before they can be enabled.

The augmentation-assisted regime uses soft-label KD. It does not combine the feature-based loss with augmentation.

No unvalidated word substitutions or arbitrary typo generation will be introduced.

## 7. Experiment Matrix

Three student sizes were compared across four training regimes.

| Student | CE | Soft-label KD | Feature KD | Augmented KD |
|---|:---:|:---:|:---:|:---:|
| S2 | Yes | Yes | Yes | Yes |
| S4 | Yes | Yes | Yes | Yes |
| S6 | Yes | Yes | Yes | Yes |

Total core configurations: 12.

Each configuration has a unique experiment ID, configuration file, training history, validation results and saved checkpoint.

The initial matrix represents one configuration per student and training regime. Additional hyperparameter searches or repeated seeds will be documented as separate experiments.

## 8. Training Procedure

All students will follow a common training procedure.

1. Load the selected student architecture.
2. Initialize its weights from the teacher.
3. Load the appropriate training targets or caches.
4. Train using the selected objective.
5. Evaluate on validation data after each epoch.
6. Select the best checkpoint using validation Macro-F1.
7. Save the model, tokenizer, configuration and training history.

The 12 reported student runs use the following recorded settings. They are
the experiment configuration, not a claim that a hyperparameter search found
optimal values:

| Setting | Recorded value |
|---|---|
| Optimizer | AdamW |
| Learning rate | 2e-5 |
| Weight decay | 0.01 |
| Epochs | 5 |
| Training batch size | 8 |
| Gradient accumulation | 2 |
| Effective batch size | 16 |
| Warmup ratio | 0.1 |
| Random seed | 42 |
| Mixed precision | FP16 on supported CUDA hardware |
| Checkpoint selection | Best validation Macro-F1 |

No hyperparameter grid search or multi-seed evaluation was performed.

## 9. Evaluation Plan

The saved student results are compared against the completed SciBERT teacher baseline.

### 9.1 Classification quality

- Accuracy.
- Macro precision.
- Macro recall.
- Macro-F1.
- Per-class precision.
- Per-class recall.
- Per-class F1.
- Confusion matrix.

Special attention will be given to the Result comparison class because it is the minority class in SciCite.

### 9.2 Model efficiency

- Total parameter count.
- Saved checkpoint size.
- CPU inference latency.
- Median latency.
- P95 latency.
- Throughput in examples per second.

### 9.3 CPU benchmarking protocol

The planned common CPU measurement procedure for SciBERT is:

- Evaluation mode.
- No gradient calculation.
- Batch size 1.
- 50 warm-up runs.
- 200 timed runs.
- Median and P95 latency.
- Hardware and software versions recorded.

SciBERT teacher/student latency and throughput were not measured. The saved
CPU-demo benchmark is separate and used batch size 1, 5 warm-up runs, and 50
measured runs; it is not evidence about SciBERT inference performance. Any
future SciBERT comparison should use the same input examples, tokenizer,
sequence length, precision, hardware, and measurement procedure.

### 9.4 Robustness evaluation

The models will be tested on validated label-preserving perturbations.

The evaluation will measure:

- Classification performance on perturbed examples.
- Prediction consistency between original and perturbed text.
- Macro-F1 changes.
- Result comparison class performance changes.

Perturbations that change the intended citation meaning will be excluded.

## 10. Result Reporting

The completed test accuracy and Macro-F1 values for all 12 student
configurations, alongside model-size summaries, are recorded in the project
README and the CSV files under `outputs/final_research_results/`. The CSV
tables preserve the saved experiment values rather than estimating results
from figures. SciBERT teacher/student inference latency and throughput and
broader robustness measurements have not been recorded.

## 11. Reproducibility and Project Constraints

- Random seed: 42.
- Dataset revision and tokenizer revision will remain pinned.
- The teacher checkpoint will remain unchanged.
- The official data splits will be preserved.
- Cache fingerprints will be validated before use.
- Student checkpoints will be saved separately.
- Training configurations and logs will be retained.
- Validation Macro-F1 will determine checkpoint selection.
- Test metrics will be used only for final comparison.
- Hardware and software details will accompany benchmark results.

## 12. Implementation and Reproduction Status

Teacher fine-tuning, dataset preparation, the sharded train-only teacher
cache, student construction/training, all four objectives, evaluation, and the
12-run experiment matrix are implemented. The local project contains saved
result JSONs and checkpoints for all 12 completed student experiments. Their
aggregate results are included in the README and
`outputs/final_research_results/`. Per-run results, model weights, processed
data, and the large teacher cache are excluded from the GitHub source snapshot;
see the README for reproduction commands and artifact requirements.

## 13. Student Pipeline and Results

The reusable student training and evaluation pipeline is implemented in
`src/distillation_intent_classification/student_training.py` and
`src/distillation_intent_classification/student_evaluation.py`. The
`scripts/run_student_experiment.py` and
`scripts/run_all_experiments.py` commands support the 12 configured
experiments, epoch-level resume, validation Macro-F1 checkpoint selection,
and completed-result skipping. Synthetic CPU tests cover all four objectives,
cache alignment, padding-masked feature loss, checkpoint outputs, resume, and
the 12-entry matrix. The local workspace contains valid result/checkpoint
pairs for all 12 experiments; raw per-run outputs are intentionally not
included in the GitHub source snapshot.

The saved S6-Feature-KD result is:

| Metric | Reported value |
|---|---:|
| Test accuracy | 0.8644 |
| Test Macro-F1 | 0.8539 |
| Parameters | 67,098,627 |
| Checkpoint size | Approximately 256.66 MiB |
| Teacher test Macro-F1 | 0.8559 |

The full-precision saved results are present in the local
`outputs/students/s6-feature-kd/result.json` and aggregate CSV. The trained
inference export at `models/s6-feature-kd/` has also been loaded and used for
prediction. Its `model.safetensors` file is 255.97 MiB (268,406,708 bytes);
the 256.66 MiB result checkpoint size includes the other saved checkpoint
files as well.

## 14. Scope and Remaining Limitations

The completed research matrix uses one seed (42), so it does not support a
statistical-significance claim or confidence intervals. The augmentation
method is limited to tokenizer-verified surrounding whitespace. SciBERT
inference latency/throughput and broader robustness measurements remain
unavailable. The selected-layer teacher hidden-state cache is approximately
9.7 GB and must be generated or supplied separately; it is not included in
the source snapshot. See the README for the preserved results and reproduction
instructions.
