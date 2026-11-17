import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import profiles
from calibration import CalibrationError, Calibrator
from config import Config
from detector import Detector, SustainedTimer
from ear import eye_aspect_ratio
from profiles import Profile


def make_eye(gap):
    return np.array([[0, 0], [3, gap], [7, gap], [10, 0], [7, -gap], [3, -gap]], float)


class TestEAR(unittest.TestCase):
    def test_open_eye(self):
        # (3+3 gaps of 6 each) -> (6+6) / (2*10) = 0.6
        self.assertAlmostEqual(eye_aspect_ratio(make_eye(3)), 0.6, places=3)

    def test_closed_eye(self):
        self.assertLess(eye_aspect_ratio(make_eye(0.2)), 0.05)

    def test_scale_invariant(self):
        self.assertAlmostEqual(eye_aspect_ratio(make_eye(3)),
                               eye_aspect_ratio(make_eye(3) * 5), places=6)


class TestProfile(unittest.TestCase):
    def test_threshold(self):
        p = Profile("a", ear_open=0.30, ear_closed=0.10)
        self.assertAlmostEqual(p.threshold(0.5), 0.20)
        self.assertAlmostEqual(p.threshold(1.0), 0.30)

    def test_save_load_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            profiles.save(d, Profile("bob", 0.31, 0.12))
            loaded = profiles.load(d, "bob")
            self.assertEqual((loaded.name, loaded.ear_open, loaded.ear_closed), ("bob", 0.31, 0.12))
            self.assertIsNone(profiles.load(d, "nobody"))


class TestCalibration(unittest.TestCase):
    def run_calibration(self, open_ear, closed_ear, face=True):
        cal = Calibrator(Config())
        t, finished = 0.0, False
        while not finished and t < 30:
            ear = (open_ear if cal.phase == "open" else closed_ear) if face else None
            finished = cal.update(ear, t)
            t += 0.05
        return cal

    def test_success(self):
        p = self.run_calibration(0.30, 0.10).result("x")
        self.assertAlmostEqual(p.ear_open, 0.30)
        self.assertAlmostEqual(p.ear_closed, 0.10)

    def test_no_face_fails(self):
        with self.assertRaises(CalibrationError):
            self.run_calibration(0.3, 0.1, face=False).result("x")

    def test_similar_values_fail(self):
        with self.assertRaises(CalibrationError):
            self.run_calibration(0.25, 0.24).result("x")


class TestDetector(unittest.TestCase):
    def setUp(self):
        self.det = Detector(Config(), Profile("a", 0.30, 0.10))  # threshold 0.20

    def test_timer(self):
        t = SustainedTimer(1.0)
        self.assertFalse(t.update(True, 0.0))
        self.assertTrue(t.update(True, 1.1))
        self.assertFalse(t.update(False, 1.2))

    def test_sustained_closure_alarms(self):
        self.assertFalse(self.det.update(0.10, 0.0).alarm)
        self.assertTrue(self.det.update(0.10, 1.1).alarm)

    def test_blink_does_not_alarm(self):
        self.det.update(0.10, 0.0)
        self.det.update(0.30, 0.3)  # eyes reopened
        self.assertFalse(self.det.update(0.30, 2.0).alarm)

    def test_alarm_clears_when_eyes_open(self):
        self.det.update(0.10, 0.0)
        self.assertTrue(self.det.update(0.10, 1.5).alarm)
        self.assertFalse(self.det.update(0.30, 1.6).alarm)

    def test_face_lost_counts_as_closed(self):
        self.det.update(None, 0.0)
        self.assertTrue(self.det.update(None, 1.1).alarm)

    def test_per_person_thresholds_differ(self):
        small_eyes = Detector(Config(), Profile("s", 0.20, 0.08))   # threshold 0.14
        self.assertFalse(small_eyes.update(0.18, 0.0).alarm)
        small_eyes.update(0.18, 0.0)
        self.assertFalse(small_eyes.update(0.18, 2.0).alarm)         # fine for them
        self.det.update(0.18, 0.0)
        self.assertTrue(self.det.update(0.18, 2.0).alarm)            # drowsy for the other person


if __name__ == "__main__":
    unittest.main()
