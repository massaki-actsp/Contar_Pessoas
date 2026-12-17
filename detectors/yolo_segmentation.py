"""Segmentação de instâncias com pesos YOLO treinados para a classe alvo."""

from pathlib import Path
from typing import Sequence

import numpy as np

from .base import Detection


class YOLOSegmentationTracker:
    """Normaliza caixas e máscaras produzidas por um modelo YOLO Segment."""

    def __init__(
        self,
        model_path: str | Path = "yolov8n-seg.pt",
        classes: Sequence[int] | None = None,
        confidence: float = 0.35,
        candidate_confidence: float = 0.05,
        model=None,
    ) -> None:
        if model is None:
            try:
                from ultralytics import YOLO
            except ImportError as exc:
                raise RuntimeError(
                    "Ultralytics não está instalado. Execute: pip install -r requirements.txt"
                ) from exc
            model = YOLO(str(model_path))
        task = getattr(model, "task", None)
        if task not in (None, "segment"):
            raise ValueError(
                f"O modelo {model_path} é da tarefa '{task}', não de segmentação. "
                "Use models/custom_seg_best.pt ou outro peso *-seg.pt."
            )
        self.model = model
        self.classes = list(classes) if classes is not None else None
        self.confidence = confidence
        if not 0.0 < candidate_confidence <= 1.0:
            raise ValueError("candidate_confidence deve estar no intervalo (0, 1].")
        # Este limiar conserva máscaras auxiliares para o pós-processamento.
        # O limiar escolhido na tela continua em ``self.confidence`` e é
        # aplicado pelo validador depois da supressão de fragmentos.
        self.candidate_confidence = candidate_confidence

    def detect(self, frame: np.ndarray) -> list[Detection]:
        results = self.model.predict(
            frame,
            classes=self.classes,
            conf=min(self.confidence, self.candidate_confidence),
            verbose=False,
        )
        if not results:
            return []
        result = results[0]
        boxes = result.boxes
        masks = result.masks
        if boxes is None or masks is None or masks.xy is None:
            return []

        box_values = boxes.xyxy.cpu().tolist()
        class_ids = boxes.cls.int().cpu().tolist()
        confidences = boxes.conf.cpu().tolist()
        track_ids = (
            [None] * len(box_values)
            if boxes.id is None
            else boxes.id.int().cpu().tolist()
        )
        names = result.names
        polygons = list(masks.xy)
        detections = []
        for box, polygon, track_id, class_id, confidence in zip(
            box_values, polygons, track_ids, class_ids, confidences
        ):
            x1, y1, x2, y2 = map(int, box)
            mask = [(int(round(x)), int(round(y))) for x, y in np.asarray(polygon)]
            if len(mask) < 3:
                continue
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
                    mask=mask,
                )
            )
        return detections
