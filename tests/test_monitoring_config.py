"""Testes dos limites estruturais e da área monitorada."""

import tempfile
import unittest
from pathlib import Path

from detectors.base import Detection
from monitoring_config import MonitoringConfig


def detection(name: str, bbox=(10, 10, 30, 30)) -> Detection:
    return Detection(None, 0, name, 0.9, bbox)


class MonitoringConfigTests(unittest.TestCase):
    def test_alert_uses_greater_than_or_equal_rule(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            config = MonitoringConfig(Path(temp) / "monitoring.json")
            config.set_threshold("Acucar", 3)

            self.assertEqual(config.evaluate([detection("Acucar")] * 2)["alerts"], [])
            alerts = config.evaluate([detection("Acucar")] * 3)["alerts"]

        self.assertEqual(len(alerts), 1)
        self.assertEqual(alerts[0]["count"], 3)
        self.assertEqual(alerts[0]["limit"], 3)

    def test_filters_objects_outside_monitoring_area(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            config = MonitoringConfig(Path(temp) / "monitoring.json")
            config.set_roi(0.0, 0.0, 0.5, 1.0)
            visible = config.filter_detections(
                [detection("Acucar", (10, 10, 30, 30)), detection("Acucar", (70, 10, 90, 30))],
                (100, 100, 3),
            )

        self.assertEqual(len(visible), 1)

    def test_height_rule_is_independent_from_total_quantity(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            config = MonitoringConfig(Path(temp) / "monitoring.json")
            config.set_quantity_alert_at("Acucar", 0)
            config.set_max_layers("Acucar", 1)
            analysis = {"classes": {"Acucar": {"max_layers": 2}}}

            result = config.evaluate([detection("Acucar")] * 3, analysis)

        self.assertEqual(len(result["alerts"]), 1)
        self.assertEqual(result["alerts"][0]["rule"], "max_layers")


if __name__ == "__main__":
    unittest.main()
