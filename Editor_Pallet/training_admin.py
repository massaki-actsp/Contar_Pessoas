"""Serviços da aba administrativa de coleta, upload e treinamento."""

from __future__ import annotations

import json
import re
import threading
import unicodedata
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from treinamento_novo.contornos import validar_contornos


def safe_class_name(value: str) -> str:
    name = unicodedata.normalize("NFKD", value.strip())
    name = name.encode("ascii", "ignore").decode("ascii")
    if not name:
        raise ValueError("Informe o nome da classe.")
    return re.sub(r"[^A-Za-z0-9_-]+", "_", name).strip("_") or "classe"


class TrainingAdmin:
    def __init__(self, project_root: str | Path, detector_manager: Any) -> None:
        self.root = Path(project_root).resolve()
        self.dataset = self.root / "dataset"
        self.models = self.root / "models"
        self.manager = detector_manager
        self.lock = threading.RLock()
        self.status: dict[str, Any] = {
            "state": "idle",
            "message": "Aguardando ação do administrador.",
        }

    def _classes(self) -> list[str]:
        yaml_path = self.dataset / "data.yaml"
        if not yaml_path.exists():
            return []
        data = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
        names = data.get("names", {})
        if isinstance(names, dict):
            return [str(names[key]) for key in sorted(names, key=lambda x: int(x))]
        return [str(item) for item in names]

    def _prepare_class(self, class_name: str) -> tuple[int, str]:
        normalized = safe_class_name(class_name)
        classes = self._classes()
        existing = next(
            (item for item in classes if safe_class_name(item).casefold() == normalized.casefold()),
            None,
        )
        if existing is not None:
            normalized = existing
        else:
            classes.append(normalized)
        for split in ("train", "val"):
            (self.dataset / "images" / split).mkdir(parents=True, exist_ok=True)
            (self.dataset / "labels" / split).mkdir(parents=True, exist_ok=True)
        data = {
            "path": self.dataset.as_posix(),
            "train": "images/train",
            "val": "images/val",
            "names": {index: name for index, name in enumerate(classes)},
        }
        (self.dataset / "data.yaml").write_text(
            yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8"
        )
        return classes.index(normalized), normalized

    @staticmethod
    def _validate_polygons(polygons: Any) -> list[list[tuple[float, float]]]:
        """Valida polígonos normalizados, um por saco visível."""
        if not isinstance(polygons, list) or not polygons:
            raise ValueError("Desenhe pelo menos um polígono para cada saco visível.")
        if len(polygons) > 200:
            raise ValueError("Limite de 200 instâncias por imagem.")
        validated = []
        for polygon in polygons:
            if not isinstance(polygon, list) or not 3 <= len(polygon) <= 1000:
                raise ValueError("Cada saco precisa de um polígono com 3 a 1000 pontos.")
            points = []
            for point in polygon:
                if not isinstance(point, (list, tuple)) or len(point) != 2:
                    raise ValueError("Ponto de polígono inválido.")
                if any(type(v) not in (int, float) or not 0 <= v <= 1 for v in point):
                    raise ValueError("Coordenadas inválidas.")
                x, y = map(float, point)
                if not (np.isfinite(x) and np.isfinite(y) and 0 <= x <= 1 and 0 <= y <= 1):
                    raise ValueError("Coordenadas devem ser finitas e estar entre 0 e 1.")
                points.append((x, y))
            contour = np.array(points, dtype=np.float32)
            if cv2.contourArea(contour) < 0.00005:
                raise ValueError("Polígono degenerado ou pequeno demais.")
            validated.append(points)
        return validated

    def save_sample(
        self, image_bytes: bytes, class_name: str, polygons: Any = None, *, negative: bool = False, split_override=None
    ) -> Path:
        if negative:
            if polygons != []:
                raise ValueError("Cena negativa precisa ter uma lista vazia.")
        else:
            polygons = [[list(pt) for pt in poly] for poly in self._validate_polygons(polygons)]
            validar_contornos(polygons)
        if not image_bytes:
            raise ValueError("Imagem vazia.")
        encoded = np.frombuffer(image_bytes, dtype=np.uint8)
        frame = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("Imagem inválida.")
        with self.lock:
            if self.status["state"] == "running":
                raise ValueError("Aguarde o fim do treinamento para inserir amostras.")
            class_id, normalized = self._prepare_class(class_name)
            prefix = normalized if polygons else "negativo"
            sequence = 1
            while True:
                split = split_override or ("val" if sequence % 5 == 0 else "train")
                stem = f"{prefix}_{sequence:06d}"
                image_path = self.dataset / "images" / split / f"{stem}.jpg"
                label_path = self.dataset / "labels" / split / f"{stem}.txt"
                if not image_path.exists() and not label_path.exists():
                    break
                sequence += 1
            lines = [
                str(class_id) + " " + " ".join(str(v) for point in poly for v in point)
                for poly in polygons
            ]
            if not cv2.imwrite(str(image_path), frame):
                raise RuntimeError("Não foi possível salvar a imagem.")
            try:
                label_path.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
            except OSError:
                image_path.unlink(missing_ok=True)
                raise
        return image_path

    def start_training(self, epochs: int, confidence: float) -> None:
        if epochs < 1 or epochs > 500:
            raise ValueError("Épocas deve estar entre 1 e 500.")
        if not 0.0 < confidence <= 1.0:
            raise ValueError("A confiança deve estar entre 1% e 100%.")
        from treinamento_novo.trainer import validate_segmentation_dataset

        # Valida antes de criar a thread para que a interface receba o erro em JSON
        # imediatamente, em vez de mostrar um treino que falha silenciosamente depois.
        validate_segmentation_dataset(self.dataset / "data.yaml")
        with self.lock:
            if self.status["state"] == "running":
                raise ValueError("Já existe um treinamento em andamento.")
            self.status = {"state": "running", "message": "Treinamento YOLO Segment iniciado."}

        def worker() -> None:
            try:
                from detectors.yolo_segmentation import YOLOSegmentationTracker
                from treinamento_novo.trainer import train_segmentation_model

                model_path = train_segmentation_model(
                    self.dataset / "data.yaml",
                    epochs=epochs,
                    output_model=self.models / "custom_seg_best.pt",
                )
                classes = self._classes()
                self.manager.replace(
                    YOLOSegmentationTracker(model_path, list(range(len(classes))), confidence),
                    f"YOLO Segment personalizado: {', '.join(classes)}",
                )
                self.status = {
                    "state": "completed",
                    "message": f"Treino concluído: {model_path}",
                }
            except Exception as exc:  # erro precisa chegar à interface administrativa
                self.status = {"state": "failed", "message": str(exc)}

        threading.Thread(target=worker, daemon=True, name="yolo-training").start()

    def import_teachable_machine(
        self,
        model_file,
        labels_file,
        selected_classes: list[str] | None,
        confidence: float,
    ) -> dict[str, Any]:
        from detectors.teachable_machine import TeachableMachineClassifier, load_labels

        target = self.models / "teachable_machine"
        target.mkdir(parents=True, exist_ok=True)
        model_path = target / "keras_model.h5"
        labels_path = target / "labels.txt"
        model_file.save(model_path)
        labels_file.save(labels_path)
        labels = load_labels(labels_path)
        selected = selected_classes or labels
        unknown = sorted(set(selected) - set(labels))
        if unknown:
            raise ValueError(f"Classes não encontradas no modelo: {', '.join(unknown)}")
        classifier = TeachableMachineClassifier(
            model_path, labels_path, selected, confidence
        )
        self.manager.replace(
            classifier, f"Teachable Machine: {', '.join(selected)}"
        )
        config = {
            "kind": "teachable_machine",
            "model": str(model_path),
            "labels": str(labels_path),
            "selected_classes": selected,
            "confidence": confidence,
        }
        (target / "config.json").write_text(
            json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        self.status = {
            "state": "completed",
            "message": "Modelo Teachable Machine importado e ativado.",
        }
        return {"labels": labels, "selected_classes": selected}

    def summary(self) -> dict[str, Any]:
        samples = len(list((self.dataset / "images").rglob("*.jpg")))
        classes = self._classes()
        sample_counts = {
            name: {"train": 0, "val": 0} for name in classes
        }
        for split in ("train", "val"):
            for label_path in (self.dataset / "labels" / split).glob("*.txt"):
                class_ids = set()
                for line in label_path.read_text(encoding="utf-8-sig").splitlines():
                    fields = line.split()
                    if fields:
                        try:
                            class_ids.add(int(fields[0]))
                        except ValueError:
                            continue
                for class_id in class_ids:
                    if 0 <= class_id < len(classes):
                        sample_counts[classes[class_id]][split] += 1
        return {
            **self.status,
            "classes": classes,
            "samples": samples,
            "sample_counts": sample_counts,
        }
