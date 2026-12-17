"""Pós-processamento geométrico de instâncias segmentadas de açúcar.

Não funde máscaras próximas nem usa IoU de caixas como prova de duplicidade.
Os limiares são heurísticas iniciais, não uma classificação aprendida.
"""
from dataclasses import asdict, dataclass
from math import isfinite
from unicodedata import combining, normalize

from detectors.base import Detection


@dataclass(frozen=True)
class InstanceValidatorConfig:
    enabled: bool = True
    min_area_ratio: float = 0.0005
    min_fill_ratio: float = 0.50
    max_aspect_ratio: float = 6.0
    duplicate_iou: float = 0.65
    containment_ratio: float = 0.75
    max_fragment_ratio: float = 0.65

    def __post_init__(self):
        if type(self.enabled) is not bool:
            raise ValueError("enabled deve ser booleano.")
        for name, low, high in (
            ("min_area_ratio", 0, 1), ("min_fill_ratio", 0, 1),
            ("max_aspect_ratio", 1, 100), ("duplicate_iou", 0.01, 1),
            ("containment_ratio", 0.01, 1), ("max_fragment_ratio", 0, 1),
        ):
            value = getattr(self, name)
            if (type(value) not in (float, int) or not isfinite(value)
                    or not low <= value <= high):
                raise ValueError(f"{name} deve estar entre {low} e {high}.")

    @classmethod
    def from_dict(cls, values):
        if not isinstance(values, dict):
            raise ValueError("Configuração do validador deve ser um objeto JSON.")
        unknown = values.keys() - asdict(cls()).keys()
        if unknown:
            raise ValueError(f"Campos desconhecidos: {', '.join(sorted(unknown))}")
        return cls(**values)

    def snapshot(self):
        return asdict(self)


@dataclass
class ValidationResult:
    detections: list[Detection]
    rejected: dict[str, int]
    raw_count: int

    def diagnostics(self):
        return {"raw_count": self.raw_count, "accepted_count": len(self.detections),
                "rejected_count": sum(self.rejected.values()),
                "reasons": dict(self.rejected)}


@dataclass
class _Mask:
    index: int
    detection: Detection
    bounds: tuple[int, int, int, int]  # limites exclusivos à direita/abaixo
    pixels: object
    area: int


def _is_sugar(name):
    return "".join(c for c in normalize("NFKD", name.casefold()) if not combining(c)).strip() == "acucar"


def _make_mask(index, detection, width, height):
    import cv2
    import numpy as np

    try:
        points = np.asarray(detection.mask, dtype=np.float64)
    except (ValueError, TypeError):
        return None
    if (points.ndim != 2 or points.shape[1] != 2 or len(points) < 3
            or not np.isfinite(points).all()):
        return None
    # Normalizador YOLO fornece coordenadas em pixels do quadro original.
    # Limita coordenadas aberrantes antes de convertê-las para inteiros.
    points = np.rint(np.clip(points, -2 * max(width, height), 3 * max(width, height))).astype(np.int32)
    if cv2.contourArea(points) <= 0:
        return None
    x1 = max(0, int(points[:, 0].min()))
    y1 = max(0, int(points[:, 1].min()))
    x2 = min(width, int(points[:, 0].max()) + 1)
    y2 = min(height, int(points[:, 1].max()) + 1)
    if x2 <= x1 or y2 <= y1:
        return None
    pixels = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
    cv2.fillPoly(pixels, [points - np.array([x1, y1], dtype=np.int32)], 1)
    area = int(cv2.countNonZero(pixels))
    if not area:
        return None
    return _Mask(index, detection, (x1, y1, x2, y2), pixels, area)


def _intersection(a, b):
    import numpy as np

    ax, ay, ar, ab = a.bounds
    bx, by, br, bb = b.bounds
    x, y, r, bottom = max(ax, bx), max(ay, by), min(ar, br), min(ab, bb)
    if x >= r or y >= bottom:
        return 0
    return int(np.count_nonzero(
        a.pixels[y-ay:bottom-ay, x-ax:r-ax] &
        b.pixels[y-by:bottom-by, x-bx:r-bx]
    ))


def validate_instances(detections, frame_shape, config=None, min_confidence=None):
    """Retorna detecções originais aceitas, na ordem original, e diagnóstico.

    Somente Acucar/Açúcar com máscara é avaliado. Outros detectores/classes
    (inclusive detecções sem máscara) passam intactos. Não altera os objetos.
    """
    config = config if config is not None else InstanceValidatorConfig()
    items = list(detections)
    rejected = {}
    removed = set()
    fused_confidence = {index: item.confidence for index, item in enumerate(items)}
    if not config.enabled:
        return ValidationResult(items, rejected, len(items))
    height, width = frame_shape[:2]
    if height <= 0 or width <= 0:
        raise ValueError("Dimensão de quadro inválida.")

    def reject(index, reason):
        removed.add(index)
        rejected[reason] = rejected.get(reason, 0) + 1

    masks = []
    for index, item in enumerate(items):
        if not _is_sugar(item.class_name) or item.mask is None:
            continue
        mask = _make_mask(index, item, width, height)
        if mask is None:
            reject(index, "invalid_mask")
            continue
        x1, y1, x2, y2 = mask.bounds
        w, h = x2 - x1, y2 - y1
        if mask.area / (width * height) < config.min_area_ratio:
            reject(index, "small_area")
        elif mask.area / (w * h) < config.min_fill_ratio:
            reject(index, "low_fill")
        elif max(w / h, h / w) > config.max_aspect_ratio:
            reject(index, "aspect_ratio")
        else:
            masks.append(mask)

    # Fragmento quase inteiramente dentro de máscara maior: preserva a maior,
    # mesmo quando a confiança do fragmento é superior. Não usa proximidade.
    larger_first = sorted(masks, key=lambda m: (-m.area, -m.detection.confidence, m.index))
    survivors = []
    for candidate in larger_first:
        container = next((
            saved for saved in survivors
            if candidate.area < saved.area
            and candidate.area / saved.area <= config.max_fragment_ratio
            and _intersection(candidate, saved) / candidate.area >= config.containment_ratio
        ), None)
        if container is not None:
            reject(candidate.index, "contained_fragment")
            fused_confidence[container.index] = max(
                fused_confidence[container.index], candidate.detection.confidence
            )
        else:
            survivors.append(candidate)

    # NMS de máscaras, não de caixas. Empate: maior área, depois ordem original.
    kept = []
    for candidate in sorted(survivors, key=lambda m: (-m.detection.confidence, -m.area, m.index)):
        duplicate = False
        for saved in kept:
            intersection = _intersection(candidate, saved)
            if intersection / (candidate.area + saved.area - intersection) >= config.duplicate_iou:
                duplicate = True
                fused_confidence[saved.index] = max(
                    fused_confidence[saved.index], candidate.detection.confidence
                )
                break
        if duplicate:
            reject(candidate.index, "duplicate_iou")
        else:
            kept.append(candidate)
    accepted = []
    for index, item in enumerate(items):
        if index in removed:
            continue
        confidence = fused_confidence.get(index, item.confidence)
        if min_confidence is not None and confidence < min_confidence:
            reject(index, "low_confidence")
            continue
        if min_confidence is not None and confidence != item.confidence:
            item = Detection(
                item.track_id, item.class_id, item.class_name, confidence,
                item.bbox, item.mask,
            )
        accepted.append(item)
    return ValidationResult(accepted, rejected, len(items))
