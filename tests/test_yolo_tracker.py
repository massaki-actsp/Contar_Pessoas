"""Testes da detecção por quadro sem carregar pesos reais."""

import unittest

import numpy as np

from detectors.yolo_tracker import YOLOTracker


class _Tensor:
    def __init__(self, values):
        self.values = values

    def cpu(self):
        return self

    def int(self):
        return self

    def tolist(self):
        return self.values


class _Boxes:
    id = None
    xyxy = _Tensor([[10, 20, 30, 60], [40, 25, 70, 80]])
    cls = _Tensor([0, 0])
    conf = _Tensor([0.91, 0.84])


class _Result:
    boxes = _Boxes()
    names = {0: "person"}


class _Model:
    def __init__(self):
        self.arguments = None

    def predict(self, frame, **arguments):
        self.arguments = arguments
        return [_Result()]


class YOLOTrackerTests(unittest.TestCase):
    def test_counts_boxes_even_without_tracking_ids(self) -> None:
        tracker = YOLOTracker.__new__(YOLOTracker)
        tracker.model = _Model()
        tracker.classes = [0]
        tracker.confidence = 0.35

        detections = tracker.detect(np.zeros((100, 100, 3), dtype=np.uint8))

        self.assertEqual(len(detections), 2)
        self.assertEqual([item.class_name for item in detections], ["person", "person"])
        self.assertEqual([item.track_id for item in detections], [None, None])
        self.assertEqual(tracker.model.arguments["classes"], [0])


if __name__ == "__main__":
    unittest.main()
