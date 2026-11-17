"""
Logic for the live CNN detector (flat layout: lives in the project root next to main.py).

    CNNEyeState  loads a trained model.pt and turns eye crops into a "closed" probability
    Smoother     averages that probability over the last few frames
    LiveDecider  combines CNN and/or EAR into the alarm decision

Only CNNEyeState needs PyTorch. The rest is plain Python, so it can be tested anywhere.
"""
import glob
import os
import sys
from collections import deque
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np

from detector import SustainedTimer

ROOT = os.path.dirname(os.path.abspath(__file__))
TRAIN_DIR = os.path.join(ROOT, "train")

# Which signal(s) may trigger the alarm
MODES = ("cnn", "ear", "either", "both")


# --------------------------------------------------------------------------- model
class CNNEyeState:
    """Wraps a checkpoint saved by train/train.py."""

    def __init__(self, checkpoint_path: str, threshold: Optional[float] = None, device: str = "cpu"):
        if TRAIN_DIR not in sys.path:
            sys.path.append(TRAIN_DIR)           # append: never shadow the root-level modules
        import torch
        from eyecnn import load_checkpoint
        from eyedata import preprocess

        self._torch = torch
        self._preprocess = preprocess             # identical resize/scaling to validation and test
        self.device = device
        self.model, saved_threshold, self.meta = load_checkpoint(checkpoint_path, device)
        self.threshold = saved_threshold if threshold is None else float(threshold)

    def closed_probability(self, crops: Dict[str, np.ndarray]) -> Optional[float]:
        """crops: {"right": 96x96 uint8, "left": ...} from eye_crops.extract_eye_crops.
        Returns the average closed-probability over the available eyes, or None if no crops."""
        if not crops:
            return None
        batch = np.stack([self._preprocess(c) for c in crops.values()])[:, None]   # (eyes, 1, 64, 64)
        with self._torch.no_grad():
            logits = self.model(self._torch.from_numpy(batch).to(self.device))
            probs = self._torch.sigmoid(logits).cpu().numpy()
        return float(np.mean(probs))

    def describe(self) -> str:
        people = self.meta.get("people", {}).get("train", [])
        return (f"mode={self.meta.get('mode', '?')}, trained on {people}, "
                f"best epoch {self.meta.get('best_epoch', '?')}, threshold {self.threshold:.2f}")


def find_latest_model(runs_dir: str) -> Optional[str]:
    """Newest model.pt anywhere under runs_dir (by modification time), or None."""
    found = glob.glob(os.path.join(runs_dir, "**", "model.pt"), recursive=True)
    return max(found, key=os.path.getmtime) if found else None


# --------------------------------------------------------------------------- decision
class Smoother:
    """Moving average over the last n probabilities. A gap (None) clears it, so stale values
    from before the face was lost are never mixed with fresh ones."""

    def __init__(self, n: int = 5):
        self._values = deque(maxlen=max(1, n))

    def update(self, value: Optional[float]) -> Optional[float]:
        if value is None:
            self._values.clear()
            return None
        self._values.append(value)
        return float(np.mean(self._values))


@dataclass
class Decision:
    cnn_prob: Optional[float]      # smoothed closed-probability; None if the CNN could not see eyes
    cnn_closed: bool
    ear_closed: Optional[bool]     # None when no EAR calibration profile is loaded
    combined_closed: bool          # this frame, according to the chosen mode
    alarm: bool                    # combined_closed held for long enough
    closed_for: float              # seconds the eyes have been closed so far
    disagree: bool                 # CNN and EAR give different answers this frame


class LiveDecider:
    """Turns per-frame signals into the alarm decision. No camera, no PyTorch.

    Anything it cannot see counts as closed (face lost, or eyes can't be cropped), the same rule
    main.py uses. The alarm needs the eyes closed for `closed_seconds` straight, which is what
    stops normal blinks from setting it off.
    """

    def __init__(self, mode: str, cnn_threshold: float, closed_seconds: float = 1.0,
                 smooth_frames: int = 5, ear_threshold: Optional[float] = None):
        self.ear_threshold = ear_threshold
        self.cnn_threshold = cnn_threshold
        self.mode = "cnn"
        self.set_mode(mode)
        self._smoother = Smoother(smooth_frames)
        self._timer = SustainedTimer(closed_seconds)

    def available_modes(self):
        return MODES if self.ear_threshold is not None else ("cnn",)

    def set_mode(self, mode: str):
        if mode not in MODES:
            raise ValueError(f"Unknown mode '{mode}'. Choose from {MODES}.")
        if mode not in self.available_modes():
            raise ValueError(f"Mode '{mode}' needs an EAR threshold (a calibration profile).")
        self.mode = mode

    def cycle_mode(self):
        modes = self.available_modes()
        self.mode = modes[(modes.index(self.mode) + 1) % len(modes)]

    def update(self, cnn_prob: Optional[float], face_found: bool,
               ear: Optional[float], now: float) -> Decision:
        smoothed = self._smoother.update(cnn_prob if face_found else None)
        cnn_closed = True if smoothed is None else smoothed >= self.cnn_threshold

        if self.ear_threshold is None:
            ear_closed = None
        elif not face_found or ear is None:
            ear_closed = True
        else:
            ear_closed = ear < self.ear_threshold

        if self.mode == "cnn":
            combined = cnn_closed
        elif self.mode == "ear":
            combined = bool(ear_closed)
        elif self.mode == "either":
            combined = cnn_closed or bool(ear_closed)
        else:                                       # "both"
            combined = cnn_closed and bool(ear_closed)

        alarm = self._timer.update(combined, now)
        return Decision(cnn_prob=smoothed, cnn_closed=cnn_closed, ear_closed=ear_closed,
                        combined_closed=combined, alarm=alarm,
                        closed_for=self._timer.elapsed(now),
                        disagree=ear_closed is not None and ear_closed != cnn_closed)