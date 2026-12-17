"""Regressões HTTP do mesmo validador usado pelo desktop."""
import tempfile
import unittest
import cv2
import numpy as np

from detectors.base import Detection
from mobile_server import create_mobile_app


def package(x, y, confidence):
    return Detection(None, 0, "Acucar", confidence, (x, y, x+80, y+45),
                     [(x, y), (x+80, y), (x+80, y+45), (x, y+45)])


class Detector:
    confidence = .35

    def __init__(self):
        self.items = [package(10, 10, .39), package(11, 10, .62)]

    def detect(self, frame):
        return self.items


class MobileValidationTests(unittest.TestCase):
    def test_duplicate_nearby_real_package_and_admin_controls(self):
        detector = Detector()
        with tempfile.TemporaryDirectory() as temp:
            client = create_mobile_app(detector, project_root=temp).test_client()
            _, jpeg = cv2.imencode(".jpg", np.zeros((200, 240, 3), dtype=np.uint8))
            def frame():
                return client.post("/api/frame", data=jpeg.tobytes(), content_type="image/jpeg").get_json()
            self.assertIn(b"validatorForm", client.get("/").data)
            client.post("/api/admin/threshold", json={"class_name": "Acucar", "limit": 2})
            for _ in range(6):
                payload = frame()
                self.assertEqual(payload["count"], 1)
                self.assertEqual(payload["instance_validation"]["rejected_count"], 1)
                self.assertFalse(payload["alerts"])
            detector.items.append(package(94, 10, .39))
            for i in range(5):
                payload = frame()
                self.assertEqual(payload["count"], 2)
                self.assertEqual(len(payload["detections"]), 2)
                self.assertEqual(bool(payload["alerts"]), i == 4)
            self.assertEqual(client.post("/api/admin/instance-validator", json={"enabled": "false"}).status_code, 400)
            self.assertEqual(client.post("/api/admin/instance-validator", json={"enabled": False}).status_code, 200)
            payload = frame()
            self.assertEqual(payload["count"], 3)
            self.assertFalse(payload["alerts"])  # contexto temporal reiniciado
            self.assertEqual(payload["instance_validation"]["rejected_count"], 0)
            fresh = create_mobile_app(detector, project_root=temp).test_client()
            self.assertFalse(fresh.get("/api/admin/instance-validator").get_json()["instance_validator"]["enabled"])
            self.assertFalse(fresh.get("/api/admin/status").get_json()["instance_validator"]["enabled"])
