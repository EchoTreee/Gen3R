import importlib.util
import unittest
from pathlib import Path

import numpy as np
import torch


def load_utils():
    path = Path(__file__).with_name("stage1_adapter_viz_utils.py")
    spec = importlib.util.spec_from_file_location("stage1_adapter_viz_utils", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Stage1AdapterVizUtilsTest(unittest.TestCase):
    def test_joint_pca_rgb_uses_shared_basis_and_returns_uint8_images(self):
        utils = load_utils()
        base = torch.linspace(-1.0, 1.0, steps=2 * 3 * 4 * 5).reshape(2, 3, 4, 5)
        shifted = base + 0.25

        left_rgb, right_rgb = utils.joint_pca_rgb(base, shifted)

        self.assertEqual(left_rgb.shape, (2, 4, 5, 3))
        self.assertEqual(right_rgb.shape, (2, 4, 5, 3))
        self.assertEqual(left_rgb.dtype, np.uint8)
        self.assertEqual(right_rgb.dtype, np.uint8)
        self.assertGreater(np.abs(left_rgb.astype(np.int16) - right_rgb.astype(np.int16)).mean(), 0)

    def test_cosine_similarity_map_shape_and_range(self):
        utils = load_utils()
        left = torch.ones(2, 3, 4, 5)
        right = torch.ones(2, 3, 4, 5)
        similarity = utils.cosine_similarity_map(left, right)

        self.assertEqual(similarity.shape, (2, 4, 5))
        self.assertTrue(torch.all(similarity <= 1.0 + 1e-6))
        self.assertTrue(torch.all(similarity >= -1.0 - 1e-6))
        self.assertTrue(torch.allclose(similarity, torch.ones_like(similarity), atol=1e-6))

    def test_make_panel_stacks_rows_and_columns(self):
        utils = load_utils()
        tile = np.zeros((16, 24, 3), dtype=np.uint8)
        panel = utils.make_panel(
            rows=[
                [("input", tile)],
                [("a", tile), ("b", tile), ("err", tile)],
            ],
            tile_size=(32, 32),
        )

        self.assertEqual(panel.dtype, np.uint8)
        self.assertEqual(panel.shape[0], 2 * (32 + 24))
        self.assertEqual(panel.shape[1], 3 * 32)


if __name__ == "__main__":
    unittest.main()
