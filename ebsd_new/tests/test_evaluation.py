import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest

import imageio.v2 as imageio
import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import auto as evaluator


class EvaluationNormalizationTests(unittest.TestCase):
    def evaluate_slice(self, sr_quaternion):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            stem = "synthetic_quats_slice_0000"
            output = root / stem
            output.mkdir()
            height = width = 8
            gt = np.zeros((height, width, 4), dtype=np.float64)
            gt[..., 0] = 1
            sr = np.broadcast_to(sr_quaternion, gt.shape).copy()
            sr_path = output / f"{stem}_ds4x.npz"
            gt_path = root / f"{stem}.npz"
            phase_path = root / "synthetic_phase_slice_0000.png"
            evaluator.save_quaternions_npz(sr, sr_path)
            evaluator.save_quaternions_npz(gt, gt_path)
            phase = np.zeros((height, width, 3), dtype=np.uint8)
            phase[:4] = (255, 0, 0)
            phase[4:] = (0, 255, 0)
            imageio.imwrite(phase_path, phase)

            inputs = [(stem, str(sr_path), str(phase_path), str(gt_path), height, width)]
            with contextlib.redirect_stdout(io.StringIO()), np.errstate(divide="ignore"):
                summary = evaluator.phase2_eval_all(inputs, str(root))

            self.assertEqual(len(summary), 1)
            self.assertTrue((output / f"misorientation_{stem}.txt").is_file())
            self.assertTrue((output / f"ipf_sr_{stem}.png").is_file())
            self.assertTrue((output / f"ipf_gt_{stem}.png").is_file())
            self.assertTrue((output / f"heatmap_{stem}.png").is_file())
            self.assertTrue((output / f"heatmap_gt10_{stem}.png").is_file())
            return summary[0]

    def test_identical_scaled_antipodal_orientations_have_zero_error(self):
        # Both phases represent exactly the same orientation as the identity GT.
        row = self.evaluate_slice(np.array([-3.0, 0.0, 0.0, 0.0]))
        np.testing.assert_allclose(row[1:4], 0.0, atol=1e-6)
        self.assertEqual(row[6], 0)
        self.assertEqual(row[7], 0.0)

    def test_known_rotation_keeps_its_angle_and_threshold_statistics(self):
        half_angle = np.radians(15)
        row = self.evaluate_slice(
            2 * np.array([np.cos(half_angle), 0.0, 0.0, np.sin(half_angle)])
        )
        np.testing.assert_allclose(row[1:4], 30.0, atol=1e-5)
        self.assertEqual(row[6], 64)
        self.assertEqual(row[7], 100.0)


if __name__ == "__main__":
    unittest.main()
