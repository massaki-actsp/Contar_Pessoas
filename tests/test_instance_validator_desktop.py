"""Executa main.run sem webcam ou janela real, com detector simulado."""
import unittest
from contextlib import ExitStack
from unittest.mock import MagicMock, patch

import numpy as np

from detectors.base import Detection
from main import build_parser, run


def package(x, score):
    return Detection(None, 0, "Acucar", score, (x, 20, x+80, 70),
                     [(x, 20), (x+80, 20), (x+80, 70), (x, 70)])


class DesktopValidationTests(unittest.TestCase):
    def test_desktop_counts_only_valid_instances(self):
        a, duplicate, b = package(10, .62), package(11, .39), package(92, .39)
        fake_detector = MagicMock()
        fake_detector.detect.return_value = [a, duplicate, b]
        capture = MagicMock()
        capture.read.return_value = (True, np.zeros((300, 300, 3), dtype=np.uint8))
        capture.isOpened.return_value = True
        capture.get.return_value = 30
        args = build_parser().parse_args(["--video", "fake.mp4"])
        with ExitStack() as stack:
            stack.enter_context(patch("detectors.yolo_segmentation.YOLOSegmentationTracker", return_value=fake_detector))
            stack.enter_context(patch("cv2.VideoCapture", return_value=capture))
            for name in ("namedWindow", "createTrackbar", "imshow", "destroyAllWindows"):
                stack.enter_context(patch("cv2." + name))
            stack.enter_context(patch("cv2.getTrackbarPos", return_value=35))
            stack.enter_context(patch("cv2.waitKey", return_value=ord("q")))
            overlay = stack.enter_context(patch("main.draw_overlay"))
            self.assertEqual(run(args), 0)
            self.assertEqual(overlay.call_args.args[1], [a, b])
            self.assertEqual(overlay.call_args.args[-1]["rejected_count"], 1)
            self.assertEqual(overlay.call_args.args[6]["classes"]["Acucar"]["max_layers"], 1)
            capture.release.assert_called_once()
