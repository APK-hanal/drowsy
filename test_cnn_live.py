"""
Tests for cnn_detector.py and cnn_live.py (flat layout: run from the project root with
`python3 -m unittest test_cnn_live`).

No camera, Arduino or trained model is needed: the camera, face tracker, alarm and PyTorch
are replaced by small fakes, so what is tested is OUR logic (decisions, timing, drawing,
key controls, how the alarm is called), not PyTorch itself.
"""
import contextlib
import importlib
import itertools
import os
import sys
import tempfile
import types
import unittest
from unittest import mock

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
sys.path.append(os.path.join(ROOT, "train"))

import eyedata        # noqa: E402  (imported for real, before any fake torch is installed)
import indices        # noqa: E402
import profiles       # noqa: E402
from cnn_detector import MODES, LiveDecider, Smoother, find_latest_model   # noqa: E402


# --------------------------------------------------------------------------- fakes
class FakeTensor:
    def __init__(self, a):
        self.a = np.asarray(a, dtype=np.float32)

    def to(self, device):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.a


def make_fake_torch():
    torch = types.ModuleType("torch")
    torch.from_numpy = lambda a: FakeTensor(a)
    torch.sigmoid = lambda t: FakeTensor(1.0 / (1.0 + np.exp(-t.a)))
    torch.no_grad = contextlib.nullcontext
    return torch


class FakeModel:
    """Returns the same logit for every eye in the batch; records the batch shape it received."""

    def __init__(self, logit_fn):
        self.logit_fn = logit_fn
        self.calls = 0
        self.last_shape = None

    def __call__(self, x):
        self.calls += 1
        self.last_shape = x.a.shape
        return FakeTensor(np.full(x.a.shape[0], self.logit_fn(), dtype=np.float32))


def fake_landmarks(width=50):
    lm = np.zeros((478, 2))
    for idx_list, (cx, cy), out in ((indices.RIGHT_EYE, (400, 200), +1), (indices.LEFT_EYE, (240, 200), -1)):
        h = width / 2
        pts = [(cx + out * h, cy), (cx + out * 8, cy - 8), (cx - out * 8, cy - 8),
               (cx - out * h, cy), (cx - out * 8, cy + 8), (cx + out * 8, cy + 8)]
        for i, p in zip(idx_list, pts):
            lm[i] = p
    return lm            # open-eye EAR = 0.32


# --------------------------------------------------------------------------- pure logic
class TestSmoother(unittest.TestCase):
    def test_moving_average_and_reset_on_gap(self):
        s = Smoother(3)
        self.assertAlmostEqual(s.update(0.9), 0.9)
        self.assertAlmostEqual(s.update(0.3), 0.6)
        self.assertIsNone(s.update(None))              # gap: forget everything
        self.assertAlmostEqual(s.update(0.1), 0.1)     # not mixed with the old 0.9 / 0.3

    def test_window_size(self):
        s = Smoother(2)
        for v in (1.0, 1.0, 0.0):
            out = s.update(v)
        self.assertAlmostEqual(out, 0.5)


def decider(mode="cnn", ear_threshold=None, closed_seconds=1.0, thr=0.5):
    return LiveDecider(mode, thr, closed_seconds, smooth_frames=1, ear_threshold=ear_threshold)


class TestLiveDecider(unittest.TestCase):
    def test_cnn_threshold(self):
        d = decider()
        self.assertTrue(d.update(0.9, True, 0.3, 0.0).cnn_closed)
        self.assertFalse(d.update(0.1, True, 0.3, 0.1).cnn_closed)

    def test_mode_truth_table(self):
        # (cnn prob, ear) -> expected combined_closed per mode. EAR threshold 0.2.
        cases = {
            "cnn":    {(0.9, 0.1): True,  (0.9, 0.3): True,  (0.1, 0.1): False, (0.1, 0.3): False},
            "ear":    {(0.9, 0.1): True,  (0.9, 0.3): False, (0.1, 0.1): True,  (0.1, 0.3): False},
            "either": {(0.9, 0.1): True,  (0.9, 0.3): True,  (0.1, 0.1): True,  (0.1, 0.3): False},
            "both":   {(0.9, 0.1): True,  (0.9, 0.3): False, (0.1, 0.1): False, (0.1, 0.3): False},
        }
        for mode, table in cases.items():
            for (prob, ear), expected in table.items():
                d = decider(mode, ear_threshold=0.2)
                self.assertEqual(d.update(prob, True, ear, 0.0).combined_closed, expected, (mode, prob, ear))

    def test_ear_modes_need_a_profile(self):
        for mode in ("ear", "either", "both"):
            with self.assertRaises(ValueError):
                decider(mode, ear_threshold=None)
        with self.assertRaises(ValueError):
            decider("nonsense")

    def test_alarm_needs_sustained_closure(self):
        d = decider(closed_seconds=1.0)
        self.assertFalse(d.update(0.9, True, 0.3, 0.0).alarm)
        self.assertFalse(d.update(0.9, True, 0.3, 0.9).alarm)
        r = d.update(0.9, True, 0.3, 1.1)
        self.assertTrue(r.alarm)
        self.assertAlmostEqual(r.closed_for, 1.1)
        self.assertFalse(d.update(0.1, True, 0.3, 1.2).alarm)      # eyes open -> alarm clears at once

    def test_blink_does_not_alarm(self):
        d = decider(closed_seconds=1.0)
        d.update(0.9, True, 0.3, 0.0)
        d.update(0.1, True, 0.3, 0.3)                              # reopened after 0.3 s
        self.assertFalse(d.update(0.1, True, 0.3, 2.0).alarm)

    def test_face_lost_counts_as_closed(self):
        d = decider()
        r = d.update(None, False, None, 0.0)
        self.assertTrue(r.cnn_closed)
        self.assertIsNone(r.cnn_prob)
        self.assertTrue(d.update(None, False, None, 1.1).alarm)

    def test_eyes_not_croppable_counts_as_closed(self):
        d = decider()
        r = d.update(None, True, 0.3, 0.0)                         # face found, but no eye crops
        self.assertTrue(r.cnn_closed)

    def test_ear_none_without_profile_and_disagreement_flag(self):
        d = decider()
        self.assertIsNone(d.update(0.9, True, 0.3, 0.0).ear_closed)
        self.assertFalse(d.update(0.9, True, 0.3, 0.1).disagree)    # no EAR -> nothing to disagree with
        d = decider("cnn", ear_threshold=0.2)
        self.assertTrue(d.update(0.9, True, 0.3, 0.0).disagree)     # CNN closed, EAR open
        self.assertFalse(d.update(0.9, True, 0.1, 0.1).disagree)    # both closed

    def test_cycle_mode(self):
        d = decider()
        d.cycle_mode()
        self.assertEqual(d.mode, "cnn")                              # no profile -> only one mode
        d = decider(ear_threshold=0.2)
        seen = []
        for _ in range(5):
            seen.append(d.mode)
            d.cycle_mode()
        self.assertEqual(seen, ["cnn", "ear", "either", "both", "cnn"])

    def test_modes_constant(self):
        self.assertEqual(MODES, ("cnn", "ear", "either", "both"))


class TestFindLatestModel(unittest.TestCase):
    def test_picks_newest_anywhere_under_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(find_latest_model(tmp))
            old = os.path.join(tmp, "a", "model.pt")
            new = os.path.join(tmp, "b", "fold", "model.pt")
            for p, t in ((old, 1000), (new, 2000)):
                os.makedirs(os.path.dirname(p))
                open(p, "w").close()
                os.utime(p, (t, t))
            self.assertEqual(find_latest_model(tmp), new)


# --------------------------------------------------------------------------- CNN wrapper
class TestCNNEyeState(unittest.TestCase):
    def build(self, logit):
        torch = make_fake_torch()
        eyecnn = types.ModuleType("eyecnn")
        self.model = FakeModel(lambda: logit)
        eyecnn.load_checkpoint = lambda path, device="cpu": (self.model, 0.42, {"mode": "demo"})
        patcher = mock.patch.dict(sys.modules, {"torch": torch, "eyecnn": eyecnn})
        patcher.start()
        self.addCleanup(patcher.stop)
        sys.modules.pop("cnn_detector", None)
        return importlib.import_module("cnn_detector").CNNEyeState("whatever.pt")

    def crops(self, n=2):
        rng = np.random.default_rng(0)
        names = ["right", "left"][:n]
        return {k: rng.integers(0, 255, (96, 96), dtype=np.uint8) for k in names}

    def test_batch_shape_and_probability(self):
        state = self.build(logit=0.0)
        self.assertAlmostEqual(state.closed_probability(self.crops(2)), 0.5, places=5)
        self.assertEqual(self.model.last_shape, (2, 1, 64, 64))
        self.assertEqual(state.threshold, 0.42)                     # taken from the checkpoint

    def test_one_eye_is_enough(self):
        state = self.build(logit=5.0)
        self.assertGreater(state.closed_probability(self.crops(1)), 0.99)
        self.assertEqual(self.model.last_shape[0], 1)

    def test_no_crops_returns_none_without_running_model(self):
        state = self.build(logit=5.0)
        self.assertIsNone(state.closed_probability({}))
        self.assertEqual(self.model.calls, 0)

    def test_threshold_override(self):
        self.build(logit=0.0)
        torch = make_fake_torch()
        with mock.patch.dict(sys.modules, {"torch": torch}):
            cls = importlib.import_module("cnn_detector").CNNEyeState
            self.assertEqual(cls("x.pt", threshold=0.7).threshold, 0.7)

    def test_describe(self):
        self.assertIn("demo", self.build(0.0).describe())


# --------------------------------------------------------------------------- whole app
def run_main(argv, n_frames=50, lost=(), keys=None, closed_range=(10, 30), with_profile=False):
    """Runs cnn_live.main() against fakes. Returns (decider, alarm_module)."""
    state = {"frame": 0}
    keys = keys or {}

    alarm_mod = types.ModuleType("alarm")
    alarm_mod.states, alarm_mod.made_with, alarm_mod.closed = [], None, False

    class RecordingAlarm:
        def set(self, on):
            alarm_mod.states.append(bool(on))

        def close(self):
            alarm_mod.closed = True

    def make_alarm(use_arduino, port, baud, heartbeat):
        alarm_mod.made_with = (use_arduino, port, baud, heartbeat)
        return RecordingAlarm()
    alarm_mod.make_alarm = make_alarm

    camera_mod = types.ModuleType("camera")

    class Camera:
        def __init__(self, index=0):
            self.i = 0

        def read(self):
            if self.i >= n_frames:
                return None
            self.i += 1
            return np.full((480, 640, 3), 128, np.uint8)

        def release(self):
            camera_mod.released = True
    camera_mod.Camera, camera_mod.released = Camera, False

    tracker_mod = types.ModuleType("tracker")

    class FaceTracker:
        def detect(self, frame):
            idx = state["frame"]
            state["frame"] += 1
            return None if idx in lost else fake_landmarks()
    tracker_mod.FaceTracker = FaceTracker

    torch_mod = make_fake_torch()
    eyecnn_mod = types.ModuleType("eyecnn")
    logit = lambda: 5.0 if closed_range[0] <= state["frame"] - 1 < closed_range[1] else -5.0
    eyecnn_mod.load_checkpoint = lambda path, device="cpu": (
        FakeModel(logit), 0.5, {"mode": "demo", "people": {"train": ["me"]}, "best_epoch": 15})

    key_calls = itertools.count()
    clock_ticks = itertools.count()

    with tempfile.TemporaryDirectory() as tmp:
        model_path = os.path.join(tmp, "model.pt")
        open(model_path, "w").close()
        prof_dir = os.path.join(tmp, "profiles")
        if with_profile:
            profiles.save(prof_dir, profiles.Profile("t", 0.30, 0.10))     # EAR threshold 0.20
        args = ["--model", model_path, "--profiles-dir", prof_dir, "--runs-dir", tmp] + argv
        with mock.patch("cv2.imshow"), mock.patch("cv2.destroyAllWindows"), \
                mock.patch("cv2.waitKey", side_effect=lambda ms: keys.get(next(key_calls), -1)), \
                mock.patch.dict(sys.modules, {"alarm": alarm_mod, "camera": camera_mod,
                                              "tracker": tracker_mod, "torch": torch_mod,
                                              "eyecnn": eyecnn_mod}):
            for name in ("cnn_live", "cnn_detector"):
                sys.modules.pop(name, None)
            cnn_live = importlib.import_module("cnn_live")
            result = cnn_live.main(args, clock=lambda: next(clock_ticks) * 0.1)
    return result, alarm_mod, camera_mod


class TestApp(unittest.TestCase):
    def test_alarm_follows_sustained_closure_and_ignores_brief_face_loss(self):
        d, alarm, camera = run_main([], n_frames=50, lost={40, 41, 42, 43})
        s = alarm.states
        self.assertEqual(len(s), 50)                                   # alarm.set called every frame
        first, last = s.index(True), len(s) - 1 - s[::-1].index(True)
        self.assertTrue(21 <= first <= 24, first)                      # closed from ~12, +1 s of holding
        self.assertTrue(30 <= last <= 33, last)                        # clears soon after eyes reopen
        self.assertFalse(any(s[:20]))
        self.assertFalse(any(s[36:]))                                  # 0.4 s without a face is not an alarm
        self.assertTrue(alarm.closed)
        self.assertTrue(camera.released)

    def test_alarm_is_off_unless_arduino_requested(self):
        _, alarm, _ = run_main([], n_frames=5)
        self.assertEqual(alarm.made_with, (False, None, 9600, 0.4))
        _, alarm, _ = run_main(["--arduino", "--port", "/dev/ttyACM0"], n_frames=5)
        self.assertEqual(alarm.made_with, (True, "/dev/ttyACM0", 9600, 0.4))

    def test_keys_change_mode_and_threshold(self):
        keys = {3: ord("m"), 4: ord("="), 5: ord("="), 6: ord("-")}
        d, alarm, _ = run_main(["--user", "t"], n_frames=12, keys=keys, with_profile=True)
        self.assertEqual(d.mode, "ear")                                # EAR needs the profile
        self.assertAlmostEqual(d.cnn_threshold, 0.55)

    def test_q_quits_early(self):
        _, alarm, _ = run_main([], n_frames=50, keys={7: ord("q")})
        self.assertEqual(len(alarm.states), 8)
        self.assertTrue(alarm.closed)

    def test_ear_mode_ignores_cnn(self):
        # CNN says closed for 20 frames, but fake eyes have a healthy EAR (0.32 > 0.20)
        d, alarm, _ = run_main(["--mode", "ear", "--user", "t"], n_frames=50, with_profile=True)
        self.assertFalse(any(alarm.states))

    def test_both_mode_needs_agreement(self):
        d, alarm, _ = run_main(["--mode", "both", "--user", "t"], n_frames=50, with_profile=True)
        self.assertFalse(any(alarm.states))                            # EAR never says closed

    def test_either_mode_follows_cnn_here(self):
        d, alarm, _ = run_main(["--mode", "either", "--user", "t"], n_frames=50, with_profile=True)
        self.assertTrue(any(alarm.states))

    def test_helpful_errors(self):
        with self.assertRaises(SystemExit) as cm:
            run_main(["--mode", "ear"], n_frames=3)                    # no profile
        self.assertIn("calibration profile", str(cm.exception))
        with tempfile.TemporaryDirectory() as empty:
            with self.assertRaises(SystemExit) as cm:
                sys.modules.pop("cnn_live", None)
                with mock.patch.dict(sys.modules, {"alarm": types.ModuleType("alarm"),
                                                   "camera": types.ModuleType("camera"),
                                                   "tracker": types.ModuleType("tracker")}):
                    for mod, attr in (("alarm", "make_alarm"), ("camera", "Camera"), ("tracker", "FaceTracker")):
                        setattr(sys.modules[mod], attr, object)
                    importlib.import_module("cnn_live").main(["--runs-dir", empty, "--profiles-dir", empty])
            self.assertIn("No trained model", str(cm.exception))


if __name__ == "__main__":
    unittest.main()