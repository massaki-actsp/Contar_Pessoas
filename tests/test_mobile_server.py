"""Testes da interface de câmera para smartphone."""

import unittest
import tempfile
import json

import cv2
import numpy as np

from detectors.base import Detection
from mobile_server import create_mobile_app


class _Detector:
    confidence = 0.35

    def detect(self, frame):
        return [
            Detection(None, 0, "person", 0.91, (10, 20, 40, 80)),
            Detection(None, 0, "person", 0.84, (50, 25, 90, 95)),
        ]


class MobileServerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = create_mobile_app(_Detector()).test_client()

    def test_home_page_contains_camera_controls(self) -> None:
        response = self.client.get("/")

        self.assertEqual(response.status_code, 200)
        self.assertIn("Câmera traseira".encode(), response.data)
        self.assertIn(b"Contagem Total", response.data)
        self.assertIn("Administração / Treinamento".encode(), response.data)
        self.assertIn(b"keras_model.h5", response.data)

    def test_processes_a_jpeg_frame(self) -> None:
        ok, jpeg = cv2.imencode(".jpg", np.zeros((120, 160, 3), dtype=np.uint8))
        self.assertTrue(ok)

        response = self.client.post(
            "/api/frame", data=jpeg.tobytes(), content_type="image/jpeg"
        )
        payload = response.get_json()

        self.assertEqual(response.status_code, 200)
        self.assertEqual(payload["count"], 2)
        self.assertEqual(payload["detections"][0]["class_name"], "person")
        self.assertEqual(payload["pile_analysis"]["max_layers"], 1)

    def test_rejects_invalid_image(self) -> None:
        response = self.client.post(
            "/api/frame", data=b"not-a-jpeg", content_type="image/jpeg"
        )

        self.assertEqual(response.status_code, 400)

    def test_webcam_training_capture_returns_json(self) -> None:
        ok, jpeg = cv2.imencode(".jpg", np.zeros((120, 160, 3), dtype=np.uint8))
        self.assertTrue(ok)
        with tempfile.TemporaryDirectory() as temp:
            client = create_mobile_app(_Detector(), project_root=temp).test_client()
            response = client.post(
                "/api/admin/sample?class_name=capacete",
                data=jpeg.tobytes(),
                content_type="image/jpeg",
                headers={"X-Polygons": json.dumps([[[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]]])},
            )

        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.is_json)
        self.assertIn("Amostra salva", response.get_json()["message"])

    def test_sample_rejects_missing_annotations(self) -> None:
        ok, jpeg = cv2.imencode(".jpg", np.zeros((120, 160, 3), dtype=np.uint8))
        self.assertTrue(ok)
        with tempfile.TemporaryDirectory() as temp:
            client = create_mobile_app(_Detector(), project_root=temp).test_client()
            response = client.post("/api/admin/sample?class_name=Acucar",
                                   data=jpeg.tobytes(), content_type="image/jpeg")
        self.assertEqual(response.status_code, 400)

    def test_configurable_limit_triggers_at_equal_quantity(self) -> None:
        ok, jpeg = cv2.imencode(".jpg", np.zeros((120, 160, 3), dtype=np.uint8))
        self.assertTrue(ok)
        with tempfile.TemporaryDirectory() as temp:
            client = create_mobile_app(_Detector(), project_root=temp).test_client()
            saved = client.post(
                "/api/admin/threshold", json={"class_name": "person", "limit": 2}
            )
            for _ in range(5):
                response = client.post(
                    "/api/frame", data=jpeg.tobytes(), content_type="image/jpeg"
                )

        self.assertEqual(saved.status_code, 200)
        payload = response.get_json()
        self.assertEqual(len(payload["alerts"]), 1)
        self.assertEqual(payload["alerts"][0]["count"], 2)

    def test_monitoring_area_can_be_saved(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            client = create_mobile_app(_Detector(), project_root=temp).test_client()
            response = client.post(
                "/api/admin/roi",
                json={"x": 0.1, "y": 0.2, "width": 0.6, "height": 0.7},
            )

        self.assertEqual(response.status_code, 200)
        self.assertAlmostEqual(response.get_json()["roi"]["x"], 0.1)

    def test_detection_confidence_changes_without_restarting(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            detector = _Detector()
            client = create_mobile_app(detector, project_root=temp).test_client()
            response = client.post(
                "/api/detection/confidence", json={"confidence": 0.62}
            )
            current = client.get("/api/detection/confidence")

        self.assertEqual(response.status_code, 200)
        self.assertAlmostEqual(detector.confidence, 0.62)
        self.assertAlmostEqual(current.get_json()["confidence"], 0.62)

    def test_training_validation_error_is_returned_as_json(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            client = create_mobile_app(_Detector(), project_root=temp).test_client()
            response = client.post(
                "/api/admin/train", json={"epochs": 1, "confidence": 0.35}
            )

        self.assertEqual(response.status_code, 400)
        self.assertTrue(response.is_json)
        self.assertIn("Dataset inexistente", response.get_json()["error"])

    def test_quantity_and_height_rules_are_saved_separately(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            client = create_mobile_app(_Detector(), project_root=temp).test_client()
            response = client.post(
                "/api/admin/rules",
                json={
                    "class_name": "person",
                    "quantity_alert_at": 10,
                    "max_layers_allowed": 2,
                },
            )
            status = client.get("/api/admin/status").get_json()

        self.assertEqual(response.status_code, 200)
        self.assertEqual(status["quantity_alert_at"]["person"], 10)
        self.assertEqual(status["max_layers_allowed"]["person"], 2)


if __name__ == "__main__":
    unittest.main()
