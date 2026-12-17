"""Agrupamento espacial de embalagens visíveis em pilhas e camadas."""

from __future__ import annotations

from collections import defaultdict
from statistics import median
from typing import Any, Iterable


def _dimensions(item: Any) -> tuple[float, float]:
    x1, y1, x2, y2 = item.bbox
    return max(1.0, x2 - x1), max(1.0, y2 - y1)


def _gaps(first: Any, second: Any) -> tuple[float, float]:
    ax1, ay1, ax2, ay2 = first.bbox
    bx1, by1, bx2, by2 = second.bbox
    horizontal = max(0.0, max(ax1, bx1) - min(ax2, bx2))
    vertical = max(0.0, max(ay1, by1) - min(ay2, by2))
    return horizontal, vertical


class PileAnalyzer:
    """Infere componentes espaciais e bandas horizontais de cada classe.

    É uma estimativa geométrica 2D: sacos totalmente ocultos não podem ser
    recuperados sem uma segunda vista ou sensor de profundidade/carga.
    """

    def __init__(
        self,
        horizontal_gap_ratio: float = 0.45,
        vertical_gap_ratio: float = 0.65,
        layer_tolerance_ratio: float = 0.42,
    ) -> None:
        self.horizontal_gap_ratio = horizontal_gap_ratio
        self.vertical_gap_ratio = vertical_gap_ratio
        self.layer_tolerance_ratio = layer_tolerance_ratio

    def _connected(self, first: Any, second: Any, median_width: float, median_height: float) -> bool:
        horizontal, vertical = _gaps(first, second)
        return (
            horizontal <= median_width * self.horizontal_gap_ratio
            and vertical <= median_height * self.vertical_gap_ratio
        )

    def analyze(self, detections: Iterable[Any]) -> dict[str, Any]:
        items = list(detections)
        by_class: dict[str, list[tuple[int, Any]]] = defaultdict(list)
        for index, item in enumerate(items):
            by_class[item.class_name].append((index, item))

        all_piles = []
        class_summary = {}
        assignment: dict[int, dict[str, int]] = {}
        next_pile_id = 1

        for class_name, indexed in sorted(by_class.items()):
            widths, heights = zip(*(_dimensions(item) for _, item in indexed))
            median_width, median_height = median(widths), median(heights)
            remaining = set(range(len(indexed)))
            components: list[list[int]] = []
            while remaining:
                seed = remaining.pop()
                component = [seed]
                queue = [seed]
                while queue:
                    current = queue.pop()
                    neighbours = [
                        candidate
                        for candidate in list(remaining)
                        if self._connected(
                            indexed[current][1], indexed[candidate][1],
                            median_width, median_height,
                        )
                    ]
                    for candidate in neighbours:
                        remaining.remove(candidate)
                        component.append(candidate)
                        queue.append(candidate)
                components.append(component)

            class_max_layers = 0
            for component in components:
                component_items = [indexed[position] for position in component]
                ordered = sorted(
                    component_items,
                    key=lambda pair: pair[1].centroid[1],
                    reverse=True,
                )
                layers: list[dict[str, Any]] = []
                tolerance = median_height * self.layer_tolerance_ratio
                for original_index, item in ordered:
                    center_y = item.centroid[1]
                    target = next(
                        (
                            layer for layer in layers
                            if abs(center_y - layer["center_y"]) <= tolerance
                        ),
                        None,
                    )
                    if target is None:
                        target = {"center_y": float(center_y), "indices": []}
                        layers.append(target)
                    target["indices"].append(original_index)
                    centers = [items[index].centroid[1] for index in target["indices"]]
                    target["center_y"] = sum(centers) / len(centers)

                layers.sort(key=lambda layer: layer["center_y"], reverse=True)
                x1 = min(item.bbox[0] for _, item in component_items)
                y1 = min(item.bbox[1] for _, item in component_items)
                x2 = max(item.bbox[2] for _, item in component_items)
                y2 = max(item.bbox[3] for _, item in component_items)
                public_layers = []
                for level, layer in enumerate(layers, start=1):
                    public_layers.append(
                        {"level": level, "count": len(layer["indices"]), "indices": layer["indices"]}
                    )
                    for detection_index in layer["indices"]:
                        assignment[detection_index] = {
                            "pile_id": next_pile_id,
                            "layer": level,
                        }
                pile = {
                    "id": next_pile_id,
                    "class_name": class_name,
                    "total_count": len(component_items),
                    "layer_count": len(layers),
                    "layers": public_layers,
                    "bbox": [x1, y1, x2, y2],
                }
                all_piles.append(pile)
                class_max_layers = max(class_max_layers, len(layers))
                next_pile_id += 1

            class_summary[class_name] = {
                "total_count": len(indexed),
                "pile_count": len(components),
                "max_layers": class_max_layers,
            }

        return {
            "total_count": len(items),
            "pile_count": len(all_piles),
            "max_layers": max((pile["layer_count"] for pile in all_piles), default=0),
            "classes": class_summary,
            "piles": all_piles,
            "assignments": assignment,
        }
