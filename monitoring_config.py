"""Limites configuráveis e avaliação dos objetos visíveis no estoque."""

from __future__ import annotations

import json
import threading
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from instance_validator import InstanceValidatorConfig


class MonitoringConfig:
    def __init__(self, path: str | Path = "config/monitoring.json") -> None:
        self.path = Path(path).resolve()
        self._lock = threading.RLock()
        self._quantity_alert_at: dict[str, int] = {}
        self._max_layers_allowed: dict[str, int] = {}
        self._roi = {"x": 0.0, "y": 0.0, "width": 1.0, "height": 1.0}
        self._validator = InstanceValidatorConfig()
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        data = json.loads(self.path.read_text(encoding="utf-8"))
        values = data.get("quantity_alert_at", data.get("thresholds", {}))
        self._quantity_alert_at = {
            str(name): int(limit)
            for name, limit in values.items()
            if str(name).strip() and int(limit) >= 0
        }
        layers = data.get("max_layers_allowed", {})
        self._max_layers_allowed = {
            str(name): int(limit)
            for name, limit in layers.items()
            if str(name).strip() and int(limit) >= 0
        }
        self._validator = InstanceValidatorConfig.from_dict(data.get("instance_validator", {}))
        roi = data.get("roi", {})
        self._roi = self._validated_roi(
            roi.get("x", 0.0), roi.get("y", 0.0),
            roi.get("width", 1.0), roi.get("height", 1.0),
        )

    @staticmethod
    def _validated_roi(x: float, y: float, width: float, height: float) -> dict[str, float]:
        x, y, width, height = map(float, (x, y, width, height))
        if not (0.0 <= x < 1.0 and 0.0 <= y < 1.0):
            raise ValueError("A posição da área deve estar entre 0 e 1.")
        if width <= 0.0 or height <= 0.0:
            raise ValueError("A largura e a altura da área devem ser maiores que zero.")
        if x + width > 1.0 or y + height > 1.0:
            raise ValueError("A área de monitoramento ultrapassa os limites da imagem.")
        return {"x": x, "y": y, "width": width, "height": height}

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps(
                {
                    "quantity_alert_at": self._quantity_alert_at,
                    "max_layers_allowed": self._max_layers_allowed,
                    "roi": self._roi,
                    "instance_validator": self._validator.snapshot(),
                },
                ensure_ascii=False,
                indent=2,
            ) + "\n",
            encoding="utf-8",
        )

    def validator_config(self) -> InstanceValidatorConfig:
        with self._lock:
            return self._validator

    def set_validator(self, values: dict) -> dict:
        config = InstanceValidatorConfig.from_dict(values)
        with self._lock:
            previous = self._validator
            self._validator = config
            try:
                self._save()
            except OSError:
                self._validator = previous
                raise
            return config.snapshot()

    def set_threshold(self, class_name: str, limit: int) -> None:
        self.set_quantity_alert_at(class_name, limit)

    def set_quantity_alert_at(self, class_name: str, limit: int) -> None:
        name = class_name.strip()
        if not name:
            raise ValueError("Informe a classe monitorada.")
        if not 0 <= limit <= 10000:
            raise ValueError("O disparo de quantidade deve estar entre 0 e 10000.")
        with self._lock:
            self._quantity_alert_at[name] = limit
            self._save()

    def set_max_layers(self, class_name: str, limit: int) -> None:
        name = class_name.strip()
        if not name:
            raise ValueError("Informe a classe monitorada.")
        if not 0 <= limit <= 100:
            raise ValueError("A altura máxima deve estar entre 0 e 100 camadas.")
        with self._lock:
            self._max_layers_allowed[name] = limit
            self._save()

    def snapshot(self) -> dict[str, int]:
        with self._lock:
            return dict(self._quantity_alert_at)

    def rules_snapshot(self) -> dict[str, dict[str, int]]:
        with self._lock:
            return {
                "quantity_alert_at": dict(self._quantity_alert_at),
                "max_layers_allowed": dict(self._max_layers_allowed),
            }

    def roi_snapshot(self) -> dict[str, float]:
        with self._lock:
            return dict(self._roi)

    def set_roi(self, x: float, y: float, width: float, height: float) -> dict[str, float]:
        roi = self._validated_roi(x, y, width, height)
        with self._lock:
            self._roi = roi
            self._save()
            return dict(self._roi)

    def filter_detections(self, detections: Iterable[Any], frame_shape) -> list[Any]:
        frame_height, frame_width = frame_shape[:2]
        roi = self.roi_snapshot()
        left = roi["x"] * frame_width
        top = roi["y"] * frame_height
        right = (roi["x"] + roi["width"]) * frame_width
        bottom = (roi["y"] + roi["height"]) * frame_height
        filtered = []
        for detection in detections:
            x1, y1, x2, y2 = detection.bbox
            center_x = (x1 + x2) / 2.0
            center_y = (y1 + y2) / 2.0
            if left <= center_x <= right and top <= center_y <= bottom:
                filtered.append(detection)
        return filtered

    def evaluate(self, detections: Iterable[Any], pile_analysis: dict[str, Any] | None = None) -> dict[str, Any]:
        counts = Counter(item.class_name for item in detections)
        with self._lock:
            quantity_alert_at = dict(self._quantity_alert_at)
            max_layers_allowed = dict(self._max_layers_allowed)
        alerts = [
            {
                "rule": "quantity_total",
                "class_name": class_name,
                "count": counts.get(class_name, 0),
                "limit": limit,
                "message": f"QUANTIDADE TOTAL ACIMA DO LIMITE: {class_name} {counts.get(class_name, 0)}/{limit}",
            }
            for class_name, limit in quantity_alert_at.items()
            if limit > 0 and counts.get(class_name, 0) >= limit
        ]
        analysis_classes = (pile_analysis or {}).get("classes", {})
        for class_name, allowed in max_layers_allowed.items():
            layers = int(analysis_classes.get(class_name, {}).get("max_layers", 0))
            if allowed > 0 and layers > allowed:
                alerts.append(
                    {
                        "rule": "max_layers",
                        "class_name": class_name,
                        "count": layers,
                        "limit": allowed,
                        "message": f"ALTURA ACIMA DO SUPORTADO: {class_name} {layers} camadas (máximo {allowed})",
                    }
                )
        return {
            "class_counts": dict(sorted(counts.items())),
            "thresholds": quantity_alert_at,
            "quantity_alert_at": quantity_alert_at,
            "max_layers_allowed": max_layers_allowed,
            "alerts": alerts,
        }
