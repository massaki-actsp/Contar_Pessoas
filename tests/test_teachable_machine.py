"""Testes do adaptador de modelos Teachable Machine."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from detectors.teachable_machine import TeachableMachineClassifier, load_labels


class _Model:
    input_shape = (None, 224, 224, 3)

    def __init__(self, prediction):
        self.prediction = prediction

    def predict(self, data, verbose=0):
        return np.asarray([self.prediction], dtype=np.float32)


class TeachableMachineTests(unittest.TestCase):
    def test_parses_numbered_labels_and_filters_selected_classes(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            labels = Path(temp) / "labels.txt"
            labels.write_text("0 Pessoa\n1 Capacete\n", encoding="utf-8")
            self.assertEqual(load_labels(labels), ["Pessoa", "Capacete"])
            classifier = TeachableMachineClassifier(
                "unused.h5", labels, ["Capacete"], 0.70, model=_Model([0.1, 0.9])
            )
            detections = classifier.detect(np.zeros((100, 160, 3), dtype=np.uint8))

            self.assertEqual(len(detections), 1)
            self.assertEqual(detections[0].class_name, "Capacete")

    def test_does_not_count_unselected_winning_class(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            labels = Path(temp) / "labels.txt"
            labels.write_text("0 Pessoa\n1 Capacete\n", encoding="utf-8")
            classifier = TeachableMachineClassifier(
                "unused.h5", labels, ["Capacete"], 0.70, model=_Model([0.9, 0.1])
            )
            self.assertEqual(classifier.detect(np.zeros((20, 20, 3), dtype=np.uint8)), [])


if __name__ == "__main__":
    unittest.main()
