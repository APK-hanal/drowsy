"""Every tunable number lives here. Change these, not the logic files."""
import os
from dataclasses import dataclass
from typing import Optional

PROJECT_ROOT = os.path.dirname(os.path.dirname(__file__))


@dataclass
class Config:
    # --- who is using it ---
    user: str = "default"
    recalibrate: bool = False
    profiles_dir: str = os.path.join(PROJECT_ROOT, "profiles")

    # --- hardware ---
    camera_index: int = 0
    use_arduino: bool = True
    port: Optional[str] = None
    baud: int = 9600
    heartbeat_seconds: float = 0.4     # how often the alarm state is re-sent

    # --- calibration ---
    calib_settle_seconds: float = 1.0  # ignored at the start of each phase (time to react)
    calib_open_seconds: float = 3.0    # recorded with eyes open
    calib_closed_seconds: float = 2.0  # recorded with eyes closed
    calib_min_samples: int = 15        # frames needed per phase (face must be visible)
    calib_min_gap: float = 0.06        # open EAR must beat closed EAR by at least this

    # --- detection ---
    threshold_position: float = 0.5    # 0 = closed EAR, 1 = open EAR. Higher = more sensitive
    closed_seconds: float = 1.0        # eyes below threshold this long -> alarm
