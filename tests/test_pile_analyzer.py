"""Testes do agrupamento espacial de sacos em pilhas e camadas."""

import unittest

from detectors.base import Detection
from pile_analyzer import PileAnalyzer


def bag(bbox, name="Acucar"):
    return Detection(None, 0, name, 0.9, bbox)


class PileAnalyzerTests(unittest.TestCase):
    def test_side_by_side_bags_share_layer_and_top_bag_adds_layer(self) -> None:
        result = PileAnalyzer().analyze(
            [bag((10, 50, 50, 90)), bag((55, 50, 95, 90)), bag((30, 5, 70, 45))]
        )

        self.assertEqual(result["total_count"], 3)
        self.assertEqual(result["pile_count"], 1)
        self.assertEqual(result["max_layers"], 2)
        self.assertEqual([layer["count"] for layer in result["piles"][0]["layers"]], [2, 1])

    def test_distant_group_is_a_separate_pile(self) -> None:
        result = PileAnalyzer().analyze(
            [bag((10, 50, 50, 90)), bag((200, 50, 240, 90))]
        )

        self.assertEqual(result["pile_count"], 2)
        self.assertEqual(result["max_layers"], 1)


if __name__ == "__main__":
    unittest.main()
