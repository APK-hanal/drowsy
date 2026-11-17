"""
Per-person calibration. Everyone's eyes are different (size, glasses, camera angle),
so instead of a fixed EAR threshold we measure each person:

    phase 1 "open"   -> eyes open, looking at the screen
    phase 2 "closed" -> eyes closed

Each phase ignores its first `calib_settle_seconds` (time to react), then records
EAR values. The median is used so a stray blink doesn't skew the result.
"""
import statistics
from typing import Dict, List, Optional

from config import Config
from profiles import Profile


class CalibrationError(Exception):
    pass


class Calibrator:
    PROMPTS = {
        "open": "Look at the screen with eyes OPEN",
        "closed": "Now CLOSE your eyes and keep them closed",
        "done": "Done",
    }

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self._phases = ["open", "closed"]
        self._index = 0
        self._phase_start: Optional[float] = None
        self._samples: Dict[str, List[float]] = {"open": [], "closed": []}

    @property
    def phase(self) -> str:
        return self._phases[self._index] if self._index < len(self._phases) else "done"

    @property
    def prompt(self) -> str:
        return self.PROMPTS[self.phase]

    def _collect_seconds(self) -> float:
        return (self.cfg.calib_open_seconds if self.phase == "open"
                else self.cfg.calib_closed_seconds)

    def progress(self, now: float) -> float:
        """0..1 progress through the current phase (for the on-screen bar)."""
        if self._phase_start is None or self.phase == "done":
            return 0.0
        total = self.cfg.calib_settle_seconds + self._collect_seconds()
        return min(1.0, (now - self._phase_start) / total)

    def update(self, ear: Optional[float], now: float) -> bool:
        """Feed one frame's EAR (None if no face). Returns True when finished."""
        if self.phase == "done":
            return True
        if self._phase_start is None:
            self._phase_start = now
        t = now - self._phase_start

        if t >= self.cfg.calib_settle_seconds and ear is not None:
            self._samples[self.phase].append(ear)

        if t >= self.cfg.calib_settle_seconds + self._collect_seconds():
            self._index += 1
            self._phase_start = now
        return self.phase == "done"

    def result(self, name: str) -> Profile:
        """Builds the profile, or raises CalibrationError if the data is unusable."""
        for phase in self._phases:
            if len(self._samples[phase]) < self.cfg.calib_min_samples:
                raise CalibrationError(
                    f"Face not visible enough during '{phase}' phase. Try again.")
        ear_open = statistics.median(self._samples["open"])
        ear_closed = statistics.median(self._samples["closed"])
        if ear_open - ear_closed < self.cfg.calib_min_gap:
            raise CalibrationError(
                "Open and closed eyes looked too similar. "
                "Check lighting/camera angle and close your eyes fully.")
        return Profile(name=name, ear_open=ear_open, ear_closed=ear_closed)
