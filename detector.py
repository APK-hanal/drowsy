"""Turns a stream of EAR values into an alarm decision."""
from dataclasses import dataclass
from typing import Optional

from config import Config
from profiles import Profile


class SustainedTimer:
    """True only once a condition has held continuously for `duration` seconds.
    This is why a normal blink (~0.1-0.4 s) never triggers the alarm."""

    def __init__(self, duration: float):
        self.duration = duration
        self._since: Optional[float] = None

    def update(self, active: bool, now: float) -> bool:
        if not active:
            self._since = None
            return False
        if self._since is None:
            self._since = now
        return now - self._since >= self.duration

    def elapsed(self, now: float) -> float:
        return 0.0 if self._since is None else now - self._since


@dataclass
class Status:
    alarm: bool
    closed_for: float   # seconds the eyes have been closed so far


class Detector:
    def __init__(self, cfg: Config, profile: Profile):
        self.threshold = profile.threshold(cfg.threshold_position)
        self._timer = SustainedTimer(cfg.closed_seconds)

    def update(self, ear: Optional[float], now: float) -> Status:
        # No face visible (head dropped / turned away) is treated as eyes closed.
        closed = ear is None or ear < self.threshold
        alarm = self._timer.update(closed, now)
        return Status(alarm=alarm, closed_for=self._timer.elapsed(now))
