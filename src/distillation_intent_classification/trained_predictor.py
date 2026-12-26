"""CPU loading and inference for the trained S6-Feature-KD checkpoint."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any


CLASS_NAMES = ("Method", "Background", "Result comparison")
MAX_SEQUENCE_LENGTH = 128
SCIBERT_VOCAB_SIZE = 31_090
REQUIRED_CHECKPOINT_FILES = (
    "config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
)


def missing_checkpoint_files(checkpoint_path: Path) -> tuple[str, ...]:
    """Return required S6 checkpoint files that are absent."""
    return tuple(
        filename
        for filename in REQUIRED_CHECKPOINT_FILES
        if not (checkpoint_path / filename).is_file()
    )


def load_s6_feature_kd_checkpoint(
    checkpoint_path: Path,
) -> tuple[Any, Any]:
    """Load the checkpoint's configured sequence-classification model on CPU."""
    import torch
    from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

    missing_files = missing_checkpoint_files(checkpoint_path)
    if missing_files:
        missing_list = ", ".join(missing_files)
        raise FileNotFoundError(
            f"S6-Feature-KD checkpoint is incomplete at {checkpoint_path}. "
            f"Missing required files: {missing_list}"
        )

    config = AutoConfig.from_pretrained(
        checkpoint_path,
        local_files_only=True,
    )
    if config.model_type != "bert":
        raise ValueError(
            "The S6-Feature-KD checkpoint must use the SciBERT BERT architecture; "
            f"config.json reports model_type={config.model_type!r}."
        )
    if config.num_hidden_layers != 6:
        raise ValueError(
            "The S6-Feature-KD checkpoint must contain six encoder layers; "
            f"config.json reports {config.num_hidden_layers}."
        )
    if config.num_labels != len(CLASS_NAMES):
        raise ValueError(
            "The S6-Feature-KD checkpoint must contain exactly three output "
            f"labels; config.json reports {config.num_labels}."
        )
    if config.vocab_size != SCIBERT_VOCAB_SIZE:
        raise ValueError(
            "The checkpoint configuration does not match the SciBERT vocabulary "
            f"size ({config.vocab_size} vs {SCIBERT_VOCAB_SIZE})."
        )

    tokenizer = AutoTokenizer.from_pretrained(
        checkpoint_path,
        local_files_only=True,
        use_fast=True,
    )
    if not tokenizer.is_fast:
        raise ValueError(
            "The local checkpoint did not load a fast tokenizer from tokenizer.json. "
            "Restore tokenizer.json and tokenizer_config.json saved from the "
            "allenai/scibert_scivocab_uncased tokenizer."
        )
    if tokenizer.vocab_size != config.vocab_size:
        raise ValueError(
            "The checkpoint tokenizer vocabulary does not match the model "
            f"configuration ({tokenizer.vocab_size} vs {config.vocab_size}). "
            "Restore the tokenizer files saved with the trained SciBERT student; "
            "do not substitute a different tokenizer."
        )

    model = AutoModelForSequenceClassification.from_pretrained(
        checkpoint_path,
        config=config,
        local_files_only=True,
        use_safetensors=True,
    )
    model.to(torch.device("cpu"))
    model.eval()
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    if parameter_count != 67_098_627:
        raise ValueError(
            "The checkpoint parameter count does not match the documented "
            f"S6 student architecture (expected 67,098,627; found {parameter_count})."
        )
    return tokenizer, model


def predict_s6_feature_kd(
    text: str,
    tokenizer: Any,
    model: Any,
) -> dict[str, Any]:
    """Predict one citation intent and return probabilities for all classes."""
    import torch

    if not text.strip():
        raise ValueError("Citation text must not be empty.")

    model_max_length = int(model.config.max_position_embeddings)
    if model_max_length < 2:
        raise ValueError(
            "The checkpoint must support at least two input tokens."
        )
    max_length = min(MAX_SEQUENCE_LENGTH, model_max_length)
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
    )
    with torch.no_grad():
        logits = model(**inputs).logits
        if (
            logits.ndim != 2
            or logits.shape[0] != 1
            or logits.shape[1] != len(CLASS_NAMES)
        ):
            raise ValueError(
                "The S6-Feature-KD model must return one set of three class logits."
            )
        probabilities = torch.softmax(logits[0], dim=-1).cpu().tolist()

    if not all(math.isfinite(probability) for probability in probabilities):
        raise ValueError("The model returned non-finite class probabilities.")

    predicted_id = max(
        range(len(probabilities)),
        key=probabilities.__getitem__,
    )
    return {
        "predicted_id": predicted_id,
        "predicted_label": CLASS_NAMES[predicted_id],
        "probabilities": dict(zip(CLASS_NAMES, probabilities)),
    }
