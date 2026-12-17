"""Regressões geométricas; polígonos simulados, não inferência de fotos."""
import tempfile
import unittest
from pathlib import Path

from detectors.base import Detection
from instance_validator import InstanceValidatorConfig, validate_instances
from monitoring_config import MonitoringConfig
from pile_analyzer import PileAnalyzer
from alert_stabilizer import AlertStabilizer


def polygon(points, confidence=0.8, name="Acucar"):
    xs, ys = zip(*points)
    return Detection(None, 0, name, confidence,
                     (min(xs), min(ys), max(xs), max(ys)), list(points))


def rect(x, y, w=100, h=60, confidence=0.8, name="Acucar"):
    return polygon([(x, y), (x+w, y), (x+w, y+h), (x, y+h)], confidence, name)


# Aproximações manuais dos dois contornos verdes da captura fornecida.
# Coordenadas da visualização reduzida (1400x620), não máscaras YOLO exportadas.
SCREENSHOT_SOLID = polygon([
    (432, 235), (466, 188), (532, 166), (604, 150), (711, 145),
    (765, 153), (796, 184), (800, 309), (756, 323), (672, 330),
    (612, 326), (540, 309), (463, 284), (432, 272)], 0.39)
SCREENSHOT_FRAGMENT = polygon([
    (920, 159), (949, 177), (978, 169), (985, 180), (1030, 174),
    (1051, 204), (1144, 165), (1070, 213), (1093, 280), (1130, 317),
    (1157, 398), (1180, 465), (1177, 492), (1160, 516), (1125, 503),
    (1106, 480), (1123, 420), (1055, 381), (981, 349), (945, 318),
    (935, 317), (933, 360), (918, 361)], 0.62)


class InstanceValidatorTests(unittest.TestCase):
    shape = (400, 600, 3)

    def validate(self, detections, **options):
        return validate_instances(detections, self.shape, InstanceValidatorConfig(**options))

    def test_screenshot_geometry_reduces_two_fragments_to_one(self):
        result = validate_instances([SCREENSHOT_SOLID, SCREENSHOT_FRAGMENT], (620, 1400, 3))
        self.assertEqual(result.detections, [SCREENSHOT_SOLID])
        self.assertEqual(result.rejected, {"low_fill": 1})

    def test_two_realistic_adjacent_packages_even_touching(self):
        for offset in (100, 103, 110):
            with self.subTest(offset=offset):
                a, b = rect(20, 30), rect(20+offset, 30, confidence=.39)
                self.assertEqual(self.validate([a, b]).detections, [a, b])

    def test_two_partially_overlapping_packages_remain(self):
        a, b = rect(20, 30), rect(90, 32)
        self.assertEqual(self.validate([a, b]).detections, [a, b])

    def test_overlapping_boxes_but_disjoint_masks_remain(self):
        a = polygon([(10, 10), (130, 10), (10, 130)])
        b = polygon([(130, 130), (130, 18), (18, 130)])
        self.assertEqual(self.validate([a, b]).detections, [a, b])

    def test_duplicate_mask_keeps_higher_confidence_and_order(self):
        a, b, c = rect(20, 30, confidence=.39), rect(22, 31, confidence=.62), rect(200, 40)
        result = self.validate([a, c, b])
        self.assertEqual(result.detections, [c, b])
        self.assertEqual(result.rejected, {"duplicate_iou": 1})

    def test_contained_fragment_keeps_larger_even_with_lower_confidence(self):
        a, b = rect(20, 30, confidence=.39), rect(40, 40, 30, 20, .95)
        result = self.validate([b, a])
        self.assertEqual(result.detections, [a])
        self.assertEqual(result.rejected, {"contained_fragment": 1})

    def test_fragment_confidence_is_fused_into_complete_mask_before_threshold(self):
        whole = rect(20, 20, 300, 180, confidence=.29)
        strong_fragment = rect(30, 30, 80, 50, confidence=.90)
        other_fragment = rect(180, 40, 100, 80, confidence=.36)

        result = validate_instances(
            [strong_fragment, whole, other_fragment],
            (240, 360, 3),
            InstanceValidatorConfig(),
            min_confidence=.35,
        )

        self.assertEqual(len(result.detections), 1)
        self.assertEqual(result.detections[0].bbox, whole.bbox)
        self.assertEqual(result.detections[0].confidence, .90)

    def test_small_valid_package_not_rejected_relative_to_larger_distant_one(self):
        a, b = rect(0, 0, 300, 150), rect(400, 200, 20, 12)
        self.assertEqual(self.validate([a, b]).detections, [a, b])

    def test_area_and_aspect_filters(self):
        result = self.validate([rect(3, 3, 2, 2), rect(30, 30, 150, 10)])
        self.assertEqual(result.rejected, {"small_area": 1, "aspect_ratio": 1})

    def test_invalid_mask_and_out_of_frame(self):
        a = Detection(None, 0, "Acucar", .9, (0, 0, 0, 0), [(0, 0)] * 3)
        b = rect(-200, -200, 10, 10)
        self.assertEqual(self.validate([a, b]).rejected, {"invalid_mask": 2})

    def test_disabled_non_sugar_and_box_only_pass_without_changes(self):
        a = rect(20, 20)
        b = rect(20, 20, name="person")
        c = Detection(None, 0, "Açúcar", .9, (0, 0, 10, 10))
        self.assertEqual(self.validate([a, a], enabled=False).detections, [a, a])
        self.assertEqual(self.validate([b, b, c]).detections, [b, b, c])
        self.assertEqual(len(self.validate([rect(20, 20, name="Açúcar"), a]).detections), 1)

    def test_config_validation_and_persistence(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "monitoring.json"
            config = MonitoringConfig(path)
            config.set_validator({"enabled": False, "min_fill_ratio": .35})
            config.set_threshold("Acucar", 2)
            restored = MonitoringConfig(path)
            self.assertFalse(restored.validator_config().enabled)
            self.assertEqual(restored.validator_config().min_fill_ratio, .35)
            self.assertEqual(restored.snapshot(), {"Acucar": 2})
            for invalid in [None, [], {"enabled": "false"}, {"duplicate_iou": 0},
                            {"min_fill_ratio": float("nan")}, {"unknown": 1}]:
                with self.assertRaises(ValueError):
                    config.set_validator(invalid)
            self.assertFalse(config.validator_config().enabled)

    def test_pipeline_count_layers_and_temporal_alert(self):
        with tempfile.TemporaryDirectory() as temp:
            config = MonitoringConfig(Path(temp) / "monitoring.json")
            config.set_threshold("Acucar", 2)
            stabilizer = AlertStabilizer()
            analyzer = PileAnalyzer()
            a, duplicate, b = rect(20, 30), rect(21, 30), rect(125, 30)
            for _ in range(12):
                valid = self.validate([a, duplicate]).detections
                result = stabilizer.update(config.evaluate(valid, analyzer.analyze(valid)))
                self.assertEqual(result["class_counts"], {"Acucar": 1})
                self.assertFalse(result["alerts"])
                self.assertFalse(result["raw_alerts"])
            for i in range(5):
                valid = self.validate([a, duplicate, b]).detections
                pile = analyzer.analyze(valid)
                result = stabilizer.update(config.evaluate(valid, pile))
                self.assertEqual(result["class_counts"], {"Acucar": 2})
                self.assertEqual(bool(result["alerts"]), i == 4)


if __name__ == "__main__":
    unittest.main()
