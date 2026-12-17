"""Testes da validação de datasets multiclasse para estoque."""

import tempfile
import unittest
from pathlib import Path

import yaml

from treinamento_novo.trainer import validate_dataset, validate_segmentation_dataset


class TrainingDatasetTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        for split in ("train", "val"):
            (self.root / "images" / split).mkdir(parents=True)
            (self.root / "labels" / split).mkdir(parents=True)
        self.yaml_path = self.root / "data.yaml"
        self.yaml_path.write_text(
            yaml.safe_dump(
                {
                    "path": self.root.as_posix(),
                    "train": "images/train",
                    "val": "images/val",
                    "names": {0: "pacote_acucar", 1: "saco_cimento"},
                },
                sort_keys=False,
            ),
            encoding="utf-8",
        )

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def add_sample(self, split: str, stem: str, class_id: int) -> None:
        (self.root / "images" / split / f"{stem}.jpg").write_bytes(b"imagem-teste")
        (self.root / "labels" / split / f"{stem}.txt").write_text(
            f"{class_id} 0.5 0.5 0.4 0.4\n", encoding="utf-8"
        )

    def test_accepts_both_stock_classes_in_train_and_validation(self) -> None:
        for class_id, name in ((0, "acucar"), (1, "cimento")):
            for index in range(4):
                self.add_sample("train", f"{name}_train_{index}", class_id)
            self.add_sample("val", f"{name}_val", class_id)

        self.assertEqual(validate_dataset(self.yaml_path), self.yaml_path.resolve())

    def test_rejects_class_missing_from_validation(self) -> None:
        for index in range(4):
            self.add_sample("train", f"acucar_train_{index}", 0)
            self.add_sample("train", f"cimento_train_{index}", 1)
        self.add_sample("val", "acucar_val", 0)

        with self.assertRaisesRegex(RuntimeError, "saco_cimento.*val"):
            validate_dataset(self.yaml_path)

    def test_segmentation_rejects_box_only_annotation(self) -> None:
        for index in range(4):
            self.add_sample("train", f"acucar_train_{index}", 0)
            self.add_sample("train", f"cimento_train_{index}", 1)
        self.add_sample("val", "acucar_val", 0)
        self.add_sample("val", "cimento_val", 1)

        with self.assertRaisesRegex(RuntimeError, "sem polígono"):
            validate_segmentation_dataset(self.yaml_path)


if __name__ == "__main__":
    unittest.main()
