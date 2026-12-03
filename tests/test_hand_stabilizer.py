from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from flowhmr.core.math.geometry import rot6d_to_rotation_matrix, rotation_matrix_to_rot6d
from flowhmr.utils.runtime_hamer import merge_fingers
from flowhmr.utils.runtime_hand_stabilizer import stabilize_final_fingers


class HandStabilizerTests(unittest.TestCase):
    def test_preserves_constant_finger_rotations_on_both_hands(self):
        frames = 5
        pose = torch.eye(3).repeat(1, frames, 52, 1, 1)
        pose[:, :, 23] = torch.from_numpy(Rotation.from_euler("z", 35, degrees=True).as_matrix())
        pose[:, :, 38] = torch.from_numpy(Rotation.from_euler("y", -25, degrees=True).as_matrix())
        output = {"rot6d": rotation_matrix_to_rot6d(pose)}
        valid = np.ones((frames, 2), dtype=bool)
        sparse = {"rotations": pose[0, :, 22:].numpy().reshape(frames, 2, 15, 3, 3), "valid": valid}
        left_only = valid.copy()
        left_only[:, 1] = False
        boxes = np.tile([10, 10, 30, 30], (frames, 2, 1)).astype(np.float32)
        context = {"velocity": np.zeros((frames, 3)), "info": {"proj_span": np.full(frames, 20.)},
                   "occlusion": None}

        with TemporaryDirectory() as folder:
            path = Path(folder) / "hands.npy"
            np.save(path, boxes)
            with patch("flowhmr.utils.runtime_hand_stabilizer._hand_context", return_value=[context, context]):
                for label, kwargs in (
                    ("dense", {}),
                    ("sparse", {"infer_mask": valid, "sparse": sparse}),
                    ("no right-hand samples", {"infer_mask": left_only, "sparse": sparse}),
                ):
                    with self.subTest(path=label):
                        result, report = stabilize_final_fingers(output, path, object(), **kwargs)
                        self.assertEqual(report["status"], "applied")
                        self.assertIs(report["rotation_writeback_verified"], True)
                        torch.testing.assert_close(rot6d_to_rotation_matrix(result["rot6d"]), pose)

    def test_rejects_the_previous_column_order(self):
        matrices = np.tile(np.eye(3, dtype=np.float32), (1, 2, 15, 1, 1))
        output = {"rot6d": rotation_matrix_to_rot6d(torch.eye(3).repeat(1, 1, 52, 1, 1))}
        valid = np.array([[True, False]])
        merge_fingers(output, matrices, valid)

        def pack_columns(matrix):
            return torch.cat((matrix[..., 0], matrix[..., 1]), dim=-1)

        with patch("flowhmr.core.math.geometry.rotation_matrix_to_rot6d", side_effect=pack_columns):
            with self.assertRaises(ValueError):
                merge_fingers(output, matrices, valid)
