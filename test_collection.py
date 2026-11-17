import csv
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import indices
from dataset import SessionWriter
from eye_crops import CROP_SIZE, extract_eye_crops


def fake_landmarks(right_center=(400, 200), left_center=(240, 200), width=50):
    """478 landmarks; only the eye points matter. Outer corners point away from the nose."""
    lm = np.zeros((478, 2))
    for idx_list, (cx, cy), outer_dx in ((indices.RIGHT_EYE, right_center, +1),
                                          (indices.LEFT_EYE, left_center, -1)):
        half = width / 2
        pts = [(cx + outer_dx * half, cy), (cx + outer_dx * 8, cy - 8), (cx - outer_dx * 8, cy - 8),
               (cx - outer_dx * half, cy), (cx - outer_dx * 8, cy + 8), (cx + outer_dx * 8, cy + 8)]
        for i, p in zip(idx_list, pts):
            lm[i] = p
    return lm


class TestEyeCrops(unittest.TestCase):
    def test_both_eyes_cropped_at_standard_size(self):
        frame = np.full((480, 640, 3), 128, np.uint8)
        crops = extract_eye_crops(frame, fake_landmarks())
        self.assertEqual(set(crops), {"right", "left"})
        for c in crops.values():
            self.assertEqual(c.shape, (CROP_SIZE, CROP_SIZE))
            self.assertEqual(c.dtype, np.uint8)

    def test_outer_corner_always_on_left(self):
        # Mark the outer-corner side of each eye with a bright patch; after cropping
        # it must be on the LEFT of both saved images (right eye needs a flip, left doesn't).
        frame = np.zeros((480, 640, 3), np.uint8)
        frame[190:210, 415:430] = 255   # right eye: outer corner is at larger x (~425)
        frame[190:210, 210:225] = 255   # left eye: outer corner is at smaller x (~215)
        crops = extract_eye_crops(frame, fake_landmarks())
        for name, c in crops.items():
            left_half, right_half = c[:, :CROP_SIZE // 2].mean(), c[:, CROP_SIZE // 2:].mean()
            self.assertGreater(left_half, right_half, name)

    def test_eye_at_frame_edge_is_skipped(self):
        frame = np.zeros((480, 640, 3), np.uint8)
        crops = extract_eye_crops(frame, fake_landmarks(right_center=(635, 200)))
        self.assertNotIn("right", crops)
        self.assertIn("left", crops)

    def test_tiny_eye_is_skipped(self):
        frame = np.zeros((480, 640, 3), np.uint8)
        self.assertEqual(extract_eye_crops(frame, fake_landmarks(width=10)), {})


class TestSessionWriter(unittest.TestCase):
    def test_files_and_manifest(self):
        with tempfile.TemporaryDirectory() as root:
            w = SessionWriter(root, "Alice Smith", "dim light")
            crop = np.zeros((CROP_SIZE, CROP_SIZE), np.uint8)
            w.save("open", "right", crop, 0.31)
            w.save("closed", "left", crop, 0.09)
            w.close()

            self.assertEqual(w.counts, {"open": 1, "closed": 1})
            self.assertTrue(os.path.exists(os.path.join(w.dir, "open", "00001_right.png")))
            self.assertTrue(os.path.exists(os.path.join(w.dir, "closed", "00002_left.png")))
            self.assertIn("Alice_Smith", w.dir)   # unsafe characters are cleaned

            with open(os.path.join(w.dir, "manifest.csv")) as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([r["label"] for r in rows], ["open", "closed"])
            self.assertEqual(rows[0]["condition"], "dim_light")
            self.assertEqual(rows[1]["ear"], "0.0900")


if __name__ == "__main__":
    unittest.main()