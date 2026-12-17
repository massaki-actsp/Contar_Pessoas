"""Detecção por quadro com Ultralytics YOLOv8."""

from pathlib import Path
from typing import Sequence

import numpy as np

from .base import Detection


class YOLOTracker:
    """Encapsula o ``model.predict`` e normaliza sua saída."""

    def __init__(
        self,
        model_path: str | Path = "yolov8n.pt",
        classes: Sequence[int] | None = None,
        confidence: float = 0.35,
    ) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError(
                "Ultralytics não está instalado. Execute: pip install -r requirements.txt"
            ) from exc

        self.model = YOLO(str(model_path))
        self.classes = list(classes) if classes is not None else None
        self.confidence = confidence

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Detecta todos os objetos-alvo presentes no quadro atual."""
        results = self.model.predict(
            frame,
            classes=self.classes,
            conf=self.confidence,
            verbose=False,
        )
        detections: list[Detection] = []
        if not results:
            return detections

        boxes = results[0].boxes
        if boxes is None:
            return detections

        names = results[0].names
        box_values = boxes.xyxy.cpu().tolist()
        track_ids: list[int | None]
        if boxes.id is None:
            track_ids = [None] * len(box_values)
        else:
            track_ids = boxes.id.int().cpu().tolist()
        for box, track_id, class_id, confidence in zip(
            box_values,
            track_ids,
            boxes.cls.int().cpu().tolist(),
            boxes.conf.cpu().tolist(),
        ):
            x1, y1, x2, y2 = map(int, box)
            detections.append(
                Detection(
                    track_id=int(track_id) if track_id is not None else None,
                    class_id=int(class_id),
                    class_name=str(
                        names.get(class_id, class_id)
                        if isinstance(names, dict)
                        else names[class_id]
                    ),
                    confidence=float(confidence),
                    bbox=(x1, y1, x2, y2),
                )
            )
        return detections
