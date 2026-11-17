"""Saves and loads each person's calibration as profiles/<name>.json."""
import json
import os
import re
from dataclasses import asdict, dataclass
from typing import Optional


@dataclass
class Profile:
    name: str
    ear_open: float      # this person's EAR with eyes open
    ear_closed: float    # this person's EAR with eyes closed

    def threshold(self, position: float = 0.5) -> float:
        """EAR below this value counts as 'eyes closed'.
        position 0 -> closed EAR, 1 -> open EAR."""
        return self.ear_closed + position * (self.ear_open - self.ear_closed)


def _path(directory: str, name: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_-]", "_", name)
    return os.path.join(directory, f"{safe}.json")


def save(directory: str, profile: Profile) -> str:
    os.makedirs(directory, exist_ok=True)
    path = _path(directory, profile.name)
    with open(path, "w") as f:
        json.dump(asdict(profile), f, indent=2)
    return path


def load(directory: str, name: str) -> Optional[Profile]:
    path = _path(directory, name)
    if not os.path.exists(path):
        return None
    try:
        with open(path) as f:
            return Profile(**json.load(f))
    except (OSError, ValueError, TypeError):
        return None
