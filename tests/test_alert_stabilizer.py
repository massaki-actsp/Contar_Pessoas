import unittest
from alert_stabilizer import AlertStabilizer

def frame(height=False, quantity=False):
    alerts = [{"rule": rule, "class_name": "Acucar", "count": 2, "limit": 1}
              for rule, active in [("max_layers", height), ("quantity_total", quantity)] if active]
    return {"alerts": alerts, "max_layers_allowed": {"Acucar": 1},
            "quantity_alert_at": {"Acucar": 1}}

class StabilizerTests(unittest.TestCase):
    def test_confirmation_and_clear(self):
        s = AlertStabilizer()
        for _ in range(4):
            self.assertFalse(s.update(frame(True))["alerts"])
        self.assertFalse(s.update(frame())["alerts"])
        for _ in range(4):
            self.assertFalse(s.update(frame(True))["alerts"])
        self.assertEqual(len(s.update(frame(True))["alerts"]), 1)
        for _ in range(9):
            self.assertEqual(len(s.update(frame())["alerts"]), 1)
        self.assertFalse(s.update(frame())["alerts"])

    def test_independent_sources_and_rules(self):
        s = AlertStabilizer()
        for _ in range(4):
            s.update(frame(True), source="a")
        self.assertFalse(s.update(frame(True), source="b")["alerts"])
        result = s.update(frame(True, True), source="a")
        self.assertEqual(result["alerts"][0]["rule"], "max_layers")
        self.assertEqual(result["pending_alerts"][0]["rule"], "quantity_total")

    def test_context_and_gap_reset(self):
        s = AlertStabilizer()
        for i in range(4):
            s.update(frame(True), context=1, now=i)
        self.assertFalse(s.update(frame(True), context=2, now=4)["alerts"])
        self.assertEqual(s.update(frame(True), context=2, now=20)["pending_alerts"][0]["frames"], 1)
