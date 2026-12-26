# SciBERT Teacher Baseline Experiment Record

## 1. Experiment overview

This record documents the SciBERT teacher baseline for **Knowledge Distillation
for Citation-Intent Classification**. The reported best checkpoint is from
epoch 2 of a 3-epoch fine-tuning run. This is a teacher baseline, not a
student-model result.

The model and tokenizer were independently reloaded from Google Drive and
successfully produced a sample prediction: **Method**.

## 2. Dataset and label mapping

- Dataset: `allenai/scicite`, configuration `default`
- Dataset revision: `4c40e64d8eebd9c0a8f27bb630cfbaeffc01c941`
- Text column: `string`
- Label column: `label`
- Maximum sequence length: 128

| Class | Dataset label | Label ID | Train | Validation | Test |
|---|---|---:|---:|---:|---:|
| Method | `method` | 0 | 2,266 | 255 | 604 |
| Background | `background` | 1 | 4,840 | 538 | 996 |
| Result comparison | `result` | 2 | 1,088 | 123 | 259 |
| **Total** |  |  | **8,194** | **916** | **1,859** |

## 3. Training configuration

| Setting | Value |
|---|---|
| Model | `allenai/scibert_scivocab_uncased` |
| Model/tokenizer revision | `24f92d32b1bfb0bcaf9ab193ff3ad01e87732fc1` |
| Epochs | 3 |
| Selected checkpoint | Epoch 2 |
| Maximum sequence length | 128 |
| Per-device training batch size | 8 |
| Gradient accumulation steps | 2 |
| Effective batch size | 16 |
| Evaluation batch size | 16 |
| Learning rate | `2e-5` |
| Weight decay | `0.01` |
| Scheduler warmup ratio | 0.1 |
| Gradient clipping | 1.0 |
| Random seed | 42 |
| Loss | Cross-entropy |
| Class weighting | Disabled |
| Oversampling | Disabled |
| Early stopping | Disabled |
| Mixed precision | FP16 |

The checked-in configuration also requires CUDA and a minimum of 6 GB free GPU
memory before training.

## 4. Validation checkpoint selection

Validation Macro-F1 was used to select the best checkpoint after each epoch.
Epoch 2 was selected with validation Macro-F1 **0.827681**, as recorded in
`outputs/teacher_training_history.json`.

## 5. Final test results

| Metric | Value |
|---|---:|
| Accuracy | 0.868747 |
| Macro precision | 0.843714 |
| Macro recall | 0.875234 |
| Macro-F1 | 0.855872 |

### Per-class results

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Method | 0.898032 | 0.831126 | 0.863285 | 604 |
| Background | 0.894791 | 0.879518 | 0.887089 | 996 |
| Result comparison | 0.738318 | 0.915058 | 0.817241 | 259 |

## 6. Confusion matrix

Rows are actual classes; columns are predicted classes. The class order on both
axes is Method, Background, Result comparison.

```text
[[502,  84,  18],
 [ 54, 876,  66],
 [  3,  19, 237]]
```

## 7. Saved artifact locations

The reported experiment outputs are:

- Best model and tokenizer: `teacher_outputs/artifacts/best_model`
- Training history: `teacher_outputs/history.json`
- Test metrics: `teacher_outputs/metrics.json`

The checked-in `configs/teacher_config.json` has default output paths
`artifacts/teacher`, `outputs/teacher_training_history.json`, and
`outputs/teacher_metrics.json`. Those defaults differ from the reported paths
above; this record preserves the paths reported for the completed run and does
not change the configuration.

## 8. Reproducibility and known data limitation

- Seed: 42.
- Dataset and tokenizer revisions are pinned in `configs/data_config.json`.
- The official train, validation, and test splits were preserved.
- The original train and validation splits contain two normalized sentence
  overlaps. No test overlap was found. These source-dataset overlaps were not
  moved or removed and may affect validation interpretation.
- Teacher training duration: 259.916 seconds.
- Inference latency: Not measured.

## 9. Result type

These are **teacher baseline results** for the fine-tuned SciBERT reference
model. They are not student-model results and do not represent a distillation
experiment.
