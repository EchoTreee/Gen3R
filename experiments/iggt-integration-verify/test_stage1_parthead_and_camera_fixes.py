import json
import tempfile
import unittest
from pathlib import Path

import torch

from gen3r.models.iggt.part_head import PartHead
from gen3r.utils.data_utils import preprocess_cameras


class Stage1PartHeadAndCameraFixTests(unittest.TestCase):
    def test_part_head_slices_full_frame_features(self):
        batch_size = 2
        full_frames = 5
        features = [
            torch.arange(batch_size * full_frames * 3 * 2 * 2).reshape(batch_size * full_frames, 3, 2, 2),
            torch.arange(batch_size * full_frames * 4 * 1 * 1).reshape(batch_size * full_frames, 4, 1, 1),
        ]

        sliced = PartHead._slice_frame_features(features, batch_size, full_frames, 1, 4, "test")

        self.assertEqual(tuple(sliced[0].shape), (batch_size * 3, 3, 2, 2))
        expected = features[0].view(batch_size, full_frames, 3, 2, 2)[:, 1:4].reshape(-1, 3, 2, 2)
        self.assertTrue(torch.equal(sliced[0], expected))
        self.assertEqual(tuple(sliced[1].shape), (batch_size * 3, 4, 1, 1))

    def test_preprocess_cameras_uses_top_level_intrinsics(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            camera_path = Path(tmpdir) / "transforms.json"
            camera_path.write_text(json.dumps({
                "w": 640,
                "h": 480,
                "fl_x": 320.0,
                "fl_y": 321.0,
                "cx": 320.0,
                "cy": 240.0,
                "frames": [
                    {
                        "file_path": "images/frame_00000.png",
                        "transform_matrix": [
                            [1, 0, 0, 0],
                            [0, 1, 0, 0],
                            [0, 0, 1, 0],
                            [0, 0, 0, 1],
                        ],
                    },
                    {
                        "file_path": "images/frame_00001.png",
                        "transform_matrix": [
                            [1, 0, 0, 1],
                            [0, 1, 0, 0],
                            [0, 0, 1, 0],
                            [0, 0, 0, 1],
                        ],
                    },
                ],
            }))

            Ks, c2ws, frame_paths = preprocess_cameras(
                camera_path,
                max_num_frames=2,
                height=480,
                width=640,
                interval=1,
                fix_start_frame=0,
            )

        self.assertEqual(tuple(c2ws.shape), (2, 4, 4))
        self.assertEqual(tuple(Ks.shape), (2, 3, 3))
        self.assertEqual(frame_paths, ["frame_00000.png", "frame_00001.png"])
        self.assertAlmostEqual(Ks[0, 0, 0].item(), 320.0)
        self.assertAlmostEqual(Ks[0, 1, 1].item(), 321.0)
        self.assertAlmostEqual(Ks[0, 0, 2].item(), 320.0)
        self.assertAlmostEqual(Ks[0, 1, 2].item(), 240.0)


if __name__ == "__main__":
    unittest.main()
