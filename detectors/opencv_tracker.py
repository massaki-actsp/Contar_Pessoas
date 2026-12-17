"""Detector leve MOG2 e rastreador de centroides por distância."""

from dataclasses import dataclass
from math import hypot

import cv2
import numpy as np

from .base import Detection


@dataclass
class _TrackState:
    centroid: tuple[int, int]
    missed: int = 0


class OpenCVTracker:
    """Segmenta primeiro plano e associa objetos ao centroide mais próximo."""

    def __init__(
        self,
        min_area: int = 1200,
        max_distance: float = 90.0,
        max_missed: int = 15,
    ) -> None:
        self.min_area = min_area
        self.max_distance = max_distance
        self.max_missed = max_missed
        self.subtractor = cv2.createBackgroundSubtractorMOG2(
            history=500, varThreshold=36, detectShadows=True
        )
        self._tracks: dict[int, _TrackState] = {}
        self._next_id = 1

    def _associate(self, centroids: list[tuple[int, int]]) -> list[int]:
        assigned: dict[int, int] = {}
        available_tracks = set(self._tracks)

        pairs: list[tuple[float, int, int]] = []
        for detection_index, centroid in enumerate(centroids):
            for track_id, state in self._tracks.items():
                distance = hypot(
                    centroid[0] - state.centroid[0], centroid[1] - state.centroid[1]
                )
                if distance <= self.max_distance:
                    pairs.append((distance, detection_index, track_id))

        used_detections: set[int] = set()
        for _, detection_index, track_id in sorted(pairs):
            if detection_index in used_detections or track_id not in available_tracks:
                continue
            assigned[detection_index] = track_id
            used_detections.add(detection_index)
            available_tracks.remove(track_id)

        for detection_index in range(len(centroids)):
            if detection_index not in assigned:
                assigned[detection_index] = self._next_id
                self._next_id += 1

        observed_ids = set(assigned.values())
        for track_id in list(self._tracks):
            if track_id not in observed_ids:
                self._tracks[track_id].missed += 1
                if self._tracks[track_id].missed > self.max_missed:
                    del self._tracks[track_id]

        for detection_index, track_id in assigned.items():
            self._tracks[track_id] = _TrackState(centroids[detection_index])
        return [assigned[index] for index in range(len(centroids))]

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Retorna regiões móveis com IDs aproximados."""
        mask = self.subtractor.apply(frame)
        _, mask = cv2.threshold(mask, 200, 255, cv2.THRESH_BINARY)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=3)
        mask = cv2.dilate(mask, kernel, iterations=2)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes: list[tuple[int, int, int, int]] = []
        for contour in contours:
            if cv2.contourArea(contour) < self.min_area:
                continue
            x, y, width, height = cv2.boundingRect(contour)
            boxes.append((x, y, x + width, y + height))

        boxes.sort(key=lambda box: box[0])
        centroids = [((x1 + x2) // 2, (y1 + y2) // 2) for x1, y1, x2, y2 in boxes]
        ids = self._associate(centroids)
        return [
            Detection(
                track_id=track_id,
                class_id=0,
                class_name="movimento",
                confidence=1.0,
                bbox=box,
            )
            for track_id, box in zip(ids, boxes)
        ]
