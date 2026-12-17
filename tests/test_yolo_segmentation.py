"""Testes da normalização de máscaras YOLO Segment."""

import unittest

import numpy as np

from detectors.yolo_segmentation import YOLOSegmentationTracker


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
    names = {0: "Acucar"}


class _Masks:
    xy = [
        np.asarray([[10, 20], [30, 20], [30, 60], [10, 60]]),
        np.asarray([[40, 25], [70, 25], [70, 80], [40, 80]]),
    ]


class _SegmentResult(_Result):
    masks = _Masks()


class _SegmentModel:
    task = "segment"

    def predict(self, frame, **arguments):
        self.arguments = arguments
        return [_SegmentResult()]


class YOLOSegmentationTests(unittest.TestCase):
    def test_returns_one_polygon_per_instance(self) -> None:
        model = _SegmentModel()
        tracker = YOLOSegmentationTracker("fake-seg.pt", [0], 0.35, model=model)

        detections = tracker.detect(np.zeros((100, 100, 3), dtype=np.uint8))

        self.assertEqual(len(detections), 2)
        self.assertEqual(len(detections[0].mask), 4)
        self.assertEqual(model.arguments["conf"], 0.05)

    def test_visible_threshold_preserves_candidates_for_fragment_validation(self) -> None:
        model = _SegmentModel()
        tracker = YOLOSegmentationTracker("fake-seg.pt", [0], 0.70, model=model)

        tracker.detect(np.zeros((100, 100, 3), dtype=np.uint8))

        self.assertEqual(tracker.confidence, 0.70)
        self.assertEqual(model.arguments["conf"], 0.05)

    def test_rejects_invalid_candidate_threshold(self) -> None:
        with self.assertRaisesRegex(ValueError, "candidate_confidence"):
            YOLOSegmentationTracker(
                "fake-seg.pt", [0], 0.35, candidate_confidence=0, model=_SegmentModel()
            )


if __name__ == "__main__":
    unittest.main()
