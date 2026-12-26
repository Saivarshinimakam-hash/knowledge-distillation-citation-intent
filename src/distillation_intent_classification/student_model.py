"""Student BERT model construction from a fine-tuned classification teacher."""

from __future__ import annotations

from collections.abc import Mapping

from transformers import BertConfig, BertForSequenceClassification


MAX_SEQUENCE_LENGTH = 128
STUDENT_LAYER_MAPPINGS: Mapping[str, tuple[int, ...]] = {
    "S2": (0, 11),
    "S4": (0, 4, 7, 11),
    "S6": (0, 2, 4, 7, 9, 11),
}


def build_student_model(
    teacher: BertForSequenceClassification,
    student_name: str,
) -> BertForSequenceClassification:
    """Create a trainable student initialized from selected teacher weights."""
    if not isinstance(teacher, BertForSequenceClassification):
        raise TypeError("teacher must be a BertForSequenceClassification model.")
    if teacher.config.model_type != "bert":
        raise ValueError("teacher must use a BERT configuration.")
    if student_name not in STUDENT_LAYER_MAPPINGS:
        raise ValueError(
            f"Unknown student {student_name!r}; expected one of "
            f"{', '.join(STUDENT_LAYER_MAPPINGS)}."
        )
    if teacher.config.num_labels != 3:
        raise ValueError("teacher must have exactly three classification labels.")
    if teacher.bert.pooler is None:
        raise ValueError("teacher must include a BERT pooler.")
    if teacher.config.max_position_embeddings < MAX_SEQUENCE_LENGTH:
        raise ValueError(
            "teacher must support at least "
            f"{MAX_SEQUENCE_LENGTH} position embeddings."
        )

    layer_mapping = STUDENT_LAYER_MAPPINGS[student_name]
    if len(teacher.bert.encoder.layer) <= max(layer_mapping):
        raise ValueError("teacher does not contain all required encoder layers.")

    config = BertConfig.from_dict(teacher.config.to_dict())
    config.num_hidden_layers = len(layer_mapping)
    config.max_position_embeddings = MAX_SEQUENCE_LENGTH

    student = BertForSequenceClassification(config)
    teacher_parameter = next(teacher.parameters())
    student.to(device=teacher_parameter.device, dtype=teacher_parameter.dtype)

    embedding_state = teacher.bert.embeddings.state_dict()
    embedding_state["position_embeddings.weight"] = embedding_state[
        "position_embeddings.weight"
    ][:MAX_SEQUENCE_LENGTH].clone()
    student.bert.embeddings.load_state_dict(embedding_state)
    student.bert.pooler.load_state_dict(teacher.bert.pooler.state_dict())

    for student_index, teacher_index in enumerate(layer_mapping):
        student.bert.encoder.layer[student_index].load_state_dict(
            teacher.bert.encoder.layer[teacher_index].state_dict()
        )

    student.classifier.load_state_dict(teacher.classifier.state_dict())
    for parameter in student.parameters():
        parameter.requires_grad_(True)
    return student


def count_parameters(model: BertForSequenceClassification) -> int:
    """Return the number of parameters in a model, including frozen parameters."""
    return sum(parameter.numel() for parameter in model.parameters())
