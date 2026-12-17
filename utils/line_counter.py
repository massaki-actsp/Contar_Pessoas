"""Contagem bidirecional em linha virtual e persistência CSV."""

import csv
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


@dataclass(frozen=True, slots=True)
class CountEvent:
    timestamp: datetime
    class_name: str
    direction: str
    track_id: int


class LineCounter:
    """Conta cruzamentos usando banda de histerese para reduzir falsos eventos."""

    def __init__(
        self,
        line_y: int,
        csv_path: str | Path = "logs_contagem.csv",
        hysteresis: int = 10,
        resume: bool = True,
    ) -> None:
        self.line_y = line_y
        self.hysteresis = max(2, hysteresis)
        self.entries = 0
        self.exits = 0
        self.entries_by_class: dict[str, int] = {}
        self.exits_by_class: dict[str, int] = {}
        self._side_by_id: dict[int, int] = {}
        self._armed_by_id: dict[int, bool] = {}
        self.csv_path = Path(csv_path)
        self._prepare_csv(reset=not resume)
        if resume:
            self._restore_totals()

    @property
    def total(self) -> int:
        return self.entries - self.exits

    def set_line_y(self, line_y: int, frame_height: int | None = None) -> None:
        """Move a linha e descarta lados antigos para não criar cruzamentos falsos."""
        maximum = max(0, frame_height - 1) if frame_height is not None else None
        new_line_y = max(0, min(line_y, maximum)) if maximum is not None else max(0, line_y)
        if new_line_y == self.line_y:
            return
        self.line_y = new_line_y
        self._side_by_id.clear()
        self._armed_by_id.clear()

    @property
    def totals_by_class(self) -> dict[str, int]:
        """Saldo (entradas - saídas) separado por classe detectada."""
        classes = self.entries_by_class.keys() | self.exits_by_class.keys()
        return {
            class_name: self.entries_by_class.get(class_name, 0)
            - self.exits_by_class.get(class_name, 0)
            for class_name in sorted(classes)
        }

    def _prepare_csv(self, reset: bool = False) -> None:
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        if reset or not self.csv_path.exists() or self.csv_path.stat().st_size == 0:
            with self.csv_path.open("w", newline="", encoding="utf-8") as file:
                csv.writer(file).writerow(["data_hora", "classe", "direcao", "id_objeto"])

    def _restore_totals(self) -> None:
        """Reconstrói o saldo a partir do histórico para persistir o estoque."""
        try:
            with self.csv_path.open("r", newline="", encoding="utf-8") as file:
                for row in csv.DictReader(file):
                    class_name = (row.get("classe") or "").strip()
                    direction = (row.get("direcao") or "").strip().upper()
                    if not class_name:
                        continue
                    if direction == "ENTRADA":
                        self.entries += 1
                        self.entries_by_class[class_name] = self.entries_by_class.get(class_name, 0) + 1
                    elif direction == "SAIDA":
                        self.exits += 1
                        self.exits_by_class[class_name] = self.exits_by_class.get(class_name, 0) + 1
        except (OSError, csv.Error) as exc:
            raise RuntimeError(f"Não foi possível restaurar o histórico {self.csv_path}: {exc}") from exc

    def _side(self, y: int) -> int:
        if y < self.line_y - self.hysteresis:
            return -1
        if y > self.line_y + self.hysteresis:
            return 1
        return 0

    def update(self, track_id: int, center_y: int, class_name: str) -> CountEvent | None:
        """Atualiza um ID e retorna um evento quando há cruzamento confirmado."""
        current_side = self._side(center_y)
        if current_side == 0:
            return None

        previous_side = self._side_by_id.get(track_id)
        if previous_side is None:
            self._side_by_id[track_id] = current_side
            self._armed_by_id[track_id] = True
            return None

        event: CountEvent | None = None
        if current_side != previous_side and self._armed_by_id.get(track_id, True):
            direction = "ENTRADA" if previous_side == -1 else "SAIDA"
            if direction == "ENTRADA":
                self.entries += 1
                self.entries_by_class[class_name] = self.entries_by_class.get(class_name, 0) + 1
            else:
                self.exits += 1
                self.exits_by_class[class_name] = self.exits_by_class.get(class_name, 0) + 1
            event = CountEvent(datetime.now(), class_name, direction, track_id)
            self._append_event(event)
            self._armed_by_id[track_id] = False

        # Reativa apenas depois que o objeto se estabiliza no novo lado.
        if current_side == previous_side:
            self._armed_by_id[track_id] = True
        self._side_by_id[track_id] = current_side
        return event

    def _append_event(self, event: CountEvent) -> None:
        with self.csv_path.open("a", newline="", encoding="utf-8") as file:
            csv.writer(file).writerow(
                [
                    event.timestamp.isoformat(timespec="seconds"),
                    event.class_name,
                    event.direction,
                    event.track_id,
                ]
            )
