"""Tipos compartilhados pelos detectores."""

from dataclasses import dataclass


@dataclass(slots=True)
class Detection:
    """Representa uma detecção, com ID de rastreamento quando disponível."""

    track_id: int | None
    class_id: int
    class_name: str
    confidence: float
    bbox: tuple[int, int, int, int]
    mask: list[tuple[int, int]] | None = None

    @property
    def centroid(self) -> tuple[int, int]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) // 2, (y1 + y2) // 2)
