"""Classificador de imagens exportado pelo Google Teachable Machine."""

from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from .base import Detection


def load_labels(path: str | Path) -> list[str]:
    labels = []
    for raw_line in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split(maxsplit=1)
        labels.append(parts[1] if len(parts) == 2 and parts[0].isdigit() else line)
    if not labels:
        raise ValueError("labels.txt não contém classes.")
    return labels


class TeachableMachineClassifier:
    """Classifica o quadro inteiro; não localiza várias instâncias."""

    def __init__(
        self,
        model_path: str | Path,
        labels_path: str | Path,
        selected_classes: Sequence[str] | None = None,
        confidence: float = 0.70,
        model=None,
    ) -> None:
        self.labels = load_labels(labels_path)
        self.selected_classes = set(selected_classes or self.labels)
        self.confidence = confidence
        if model is None:
            try:
                from tensorflow.keras.models import load_model
            except ImportError as exc:
                raise RuntimeError(
                    "TensorFlow é necessário para modelos .h5. Execute: "
                    "pip install -r requirements-teachable-machine.txt"
                ) from exc
            model = load_model(str(model_path), compile=False)
        self.model = model
        shape = getattr(model, "input_shape", (None, 224, 224, 3))
        self.input_height = int(shape[1] or 224)
        self.input_width = int(shape[2] or 224)

    def detect(self, frame: np.ndarray) -> list[Detection]:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (self.input_width, self.input_height))
        data = resized.astype(np.float32).reshape(
            1, self.input_height, self.input_width, 3
        )
        data = (data / 127.5) - 1.0
        prediction = np.asarray(self.model.predict(data, verbose=0))[0]
        class_id = int(np.argmax(prediction))
        score = float(prediction[class_id])
        class_name = self.labels[class_id]
        if score < self.confidence or class_name not in self.selected_classes:
            return []
        height, width = frame.shape[:2]
        return [
            Detection(None, class_id, class_name, score, (0, 0, width - 1, height - 1))
        ]
