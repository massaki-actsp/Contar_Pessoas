"""Testes das opções lógicas do seletor de webcam."""

import unittest

from main import camera_description, prepare_camera_indices


class CameraSelectorTests(unittest.TestCase):
    def test_selects_configured_smartphone_camera(self) -> None:
        indices, option = prepare_camera_indices(3, [0, 1, 2, 3])

        self.assertEqual(option, 3)
        self.assertEqual(
            camera_description(option, indices),
            "Webcam: 3 - Smartphone frontal (indice 3)",
        )

    def test_keeps_unlisted_initial_camera_as_native_option(self) -> None:
        indices, option = prepare_camera_indices(7, [0, 1, 2, 3])

        self.assertEqual(option, 0)
        self.assertEqual(indices, [7, 1, 2, 3])

    def test_rejects_incomplete_camera_mapping(self) -> None:
        with self.assertRaisesRegex(ValueError, "quatro índices"):
            prepare_camera_indices(0, [0, 1])


if __name__ == "__main__":
    unittest.main()
