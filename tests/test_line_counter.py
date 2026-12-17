"""Testes da contagem bidirecional sem dependências de câmera."""

import tempfile
import unittest
from pathlib import Path

from utils.line_counter import LineCounter


class LineCounterTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.csv_path = Path(self.temp_dir.name) / "eventos.csv"
        self.counter = LineCounter(line_y=100, csv_path=self.csv_path, hysteresis=5)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_counts_entry_from_top_to_bottom(self) -> None:
        self.assertIsNone(self.counter.update(7, 80, "person"))
        event = self.counter.update(7, 120, "person")
        self.assertIsNotNone(event)
        self.assertEqual(event.direction, "ENTRADA")
        self.assertEqual((self.counter.entries, self.counter.exits, self.counter.total), (1, 0, 1))

    def test_counts_exit_from_bottom_to_top(self) -> None:
        self.counter.update(8, 120, "person")
        event = self.counter.update(8, 80, "person")
        self.assertEqual(event.direction, "SAIDA")
        self.assertEqual((self.counter.entries, self.counter.exits, self.counter.total), (0, 1, -1))

    def test_hysteresis_ignores_points_inside_band(self) -> None:
        self.counter.update(9, 80, "person")
        self.assertIsNone(self.counter.update(9, 98, "person"))
        self.assertIsNone(self.counter.update(9, 103, "person"))
        self.assertEqual(self.counter.entries, 0)

    def test_moving_line_resets_track_sides_without_resetting_totals(self) -> None:
        self.counter.update(31, 80, "person")
        self.counter.update(31, 120, "person")
        self.assertEqual(self.counter.entries, 1)

        self.counter.update(32, 80, "person")
        self.counter.set_line_y(70, frame_height=200)

        self.assertIsNone(self.counter.update(32, 80, "person"))
        self.assertEqual((self.counter.line_y, self.counter.entries), (70, 1))

    def test_line_position_is_clamped_to_frame(self) -> None:
        self.counter.set_line_y(999, frame_height=240)
        self.assertEqual(self.counter.line_y, 239)

        self.counter.set_line_y(-20, frame_height=240)
        self.assertEqual(self.counter.line_y, 0)

    def test_csv_contains_event(self) -> None:
        self.counter.update(10, 70, "capacete")
        self.counter.update(10, 130, "capacete")
        content = self.csv_path.read_text(encoding="utf-8")
        self.assertIn("data_hora,classe,direcao,id_objeto", content)
        self.assertIn("capacete,ENTRADA,10", content)

    def test_keeps_independent_stock_balance_by_class(self) -> None:
        self.counter.update(11, 70, "pacote_acucar")
        self.counter.update(11, 130, "pacote_acucar")
        self.counter.update(12, 130, "saco_cimento")
        self.counter.update(12, 70, "saco_cimento")

        self.assertEqual(self.counter.entries_by_class, {"pacote_acucar": 1})
        self.assertEqual(self.counter.exits_by_class, {"saco_cimento": 1})
        self.assertEqual(
            self.counter.totals_by_class,
            {"pacote_acucar": 1, "saco_cimento": -1},
        )

    def test_restores_stock_balance_from_csv(self) -> None:
        self.counter.update(21, 70, "pacote_acucar")
        self.counter.update(21, 130, "pacote_acucar")

        restored = LineCounter(line_y=100, csv_path=self.csv_path, hysteresis=5)

        self.assertEqual(restored.entries, 1)
        self.assertEqual(restored.exits, 0)
        self.assertEqual(restored.totals_by_class, {"pacote_acucar": 1})

    def test_can_start_a_new_inventory_session(self) -> None:
        self.counter.update(22, 70, "saco_cimento")
        self.counter.update(22, 130, "saco_cimento")

        reset = LineCounter(line_y=100, csv_path=self.csv_path, hysteresis=5, resume=False)

        self.assertEqual((reset.entries, reset.exits, reset.total), (0, 0, 0))
        self.assertEqual(reset.totals_by_class, {})


if __name__ == "__main__":
    unittest.main()
