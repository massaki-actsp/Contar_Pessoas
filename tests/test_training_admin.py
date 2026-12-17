"""Testes do módulo administrativo de treinamento."""

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from training_admin import TrainingAdmin


class _Manager:
    def replace(self, detector, description):
        self.detector = detector
        self.description = description


class TrainingAdminTests(unittest.TestCase):
    def test_saves_four_train_and_one_validation_sample(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            admin = TrainingAdmin(temp, _Manager())
            ok, jpeg = cv2.imencode(".jpg", np.zeros((80, 100, 3), dtype=np.uint8))
            self.assertTrue(ok)

            for _ in range(5):
                admin.save_sample(jpeg.tobytes(), "caixa leite")

            root = Path(temp) / "dataset"
            self.assertEqual(len(list((root / "images/train").glob("*.jpg"))), 4)
            self.assertEqual(len(list((root / "images/val").glob("*.jpg"))), 1)
            self.assertEqual(admin.summary()["classes"], ["caixa_leite"])

    def test_reuses_class_ignoring_accents_and_case(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            admin = TrainingAdmin(temp, _Manager())
            ok, jpeg = cv2.imencode(".jpg", np.zeros((80, 100, 3), dtype=np.uint8))
            self.assertTrue(ok)

            for name in ("Açúcar", "acucar", "ACUCAR", "Acucar", "açúcar"):
                admin.save_sample(jpeg.tobytes(), name)

            summary = admin.summary()

        self.assertEqual(summary["classes"], ["Acucar"])
        self.assertEqual(summary["sample_counts"]["Acucar"], {"train": 4, "val": 1})


if __name__ == "__main__":
    unittest.main()
