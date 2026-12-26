import sys
from pathlib import Path
import unittest

import torch
from transformers import BertConfig, BertForSequenceClassification


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from distillation_intent_classification.student_model import (
    MAX_SEQUENCE_LENGTH,
    STUDENT_LAYER_MAPPINGS,
    build_student_model,
    count_parameters,
)


LABEL_TO_ID = {
    "Method": 0,
    "Background": 1,
    "Result comparison": 2,
}


def make_teacher() -> BertForSequenceClassification:
    config = BertConfig(
        vocab_size=97,
        hidden_size=24,
        num_hidden_layers=12,
        num_attention_heads=4,
        intermediate_size=48,
        max_position_embeddings=MAX_SEQUENCE_LENGTH,
        type_vocab_size=2,
        num_labels=3,
        id2label={index: label for label, index in LABEL_TO_ID.items()},
        label2id=LABEL_TO_ID,
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
    )
    return BertForSequenceClassification(config)


class StudentModelTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(17)
        self.teacher = make_teacher()

    def test_students_copy_config_and_required_weights(self) -> None:
        self.assertEqual(
            STUDENT_LAYER_MAPPINGS,
            {
                "S2": (0, 11),
                "S4": (0, 4, 7, 11),
                "S6": (0, 2, 4, 7, 9, 11),
            },
        )
        expected_parameter_counts = {"S2": 15915, "S4": 25659, "S6": 35403}

        for student_name, teacher_layers in STUDENT_LAYER_MAPPINGS.items():
            with self.subTest(student=student_name):
                student = build_student_model(self.teacher, student_name)

                self.assertEqual(len(student.bert.encoder.layer), len(teacher_layers))
                self.assertEqual(student.config.hidden_size, 24)
                self.assertEqual(student.config.num_attention_heads, 4)
                self.assertEqual(student.config.intermediate_size, 48)
                self.assertEqual(student.config.vocab_size, self.teacher.config.vocab_size)
                self.assertEqual(
                    student.config.type_vocab_size,
                    self.teacher.config.type_vocab_size,
                )
                self.assertEqual(student.config.max_position_embeddings, 128)
                self.assertEqual(student.config.num_labels, 3)
                self.assertEqual(student.config.id2label, self.teacher.config.id2label)
                self.assertEqual(student.config.label2id, self.teacher.config.label2id)

                source_embeddings = self.teacher.bert.embeddings.state_dict()
                target_embeddings = student.bert.embeddings.state_dict()
                for name, source_value in source_embeddings.items():
                    if name == "position_embeddings.weight":
                        source_value = source_value[:MAX_SEQUENCE_LENGTH]
                    self.assertTrue(torch.equal(target_embeddings[name], source_value))

                for name, source_value in self.teacher.bert.pooler.state_dict().items():
                    self.assertTrue(
                        torch.equal(student.bert.pooler.state_dict()[name], source_value)
                    )
                for name, source_value in self.teacher.classifier.state_dict().items():
                    self.assertTrue(
                        torch.equal(student.classifier.state_dict()[name], source_value)
                    )
                for student_index, teacher_index in enumerate(teacher_layers):
                    source_state = self.teacher.bert.encoder.layer[
                        teacher_index
                    ].state_dict()
                    target_state = student.bert.encoder.layer[
                        student_index
                    ].state_dict()
                    self.assertEqual(source_state.keys(), target_state.keys())
                    for name, source_value in source_state.items():
                        self.assertTrue(torch.equal(target_state[name], source_value))

                self.assertTrue(all(parameter.requires_grad for parameter in student.parameters()))
                self.assertGreater(count_parameters(student), 0)
                self.assertEqual(
                    count_parameters(student),
                    sum(parameter.numel() for parameter in student.parameters()),
                )
                self.assertEqual(
                    count_parameters(student), expected_parameter_counts[student_name]
                )


    def test_forward_logits_and_hidden_state_layer_indexing(self) -> None:
        student = build_student_model(self.teacher, "S2")

        input_ids = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])
        attention_mask = torch.ones_like(input_ids)

        student.eval()
        with torch.no_grad():
            output = student(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
            )

            embedding_output = student.bert.embeddings(input_ids=input_ids)

        # Check classification output
        self.assertEqual(tuple(output.logits.shape), (2, 3))

        # Check hidden-state count: embedding + 2 encoder layers
        self.assertEqual(len(output.hidden_states), 3)

        # Index 0 must represent the embedding output
        torch.testing.assert_close(
            output.hidden_states[0],
            embedding_output,
        )

        # Indices 1 and 2 must represent the two student encoder layers
        for index in range(1, 3):
            self.assertEqual(
                tuple(output.hidden_states[index].shape),
                (2, 4, 24),
            )

        for hidden_state in output.hidden_states:
            self.assertTrue(torch.isfinite(hidden_state).all())
        self.assertTrue(torch.isfinite(output.logits).all())

    def test_unknown_student_name_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "Unknown student"):
            build_student_model(self.teacher, "S3")


if __name__ == "__main__":
    unittest.main()
