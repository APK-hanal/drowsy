"""Writes one recording session to disk.

    data/<person>/<session>/open/00001_right.png
    data/<person>/<session>/closed/00002_left.png
    data/<person>/<session>/manifest.csv     (one row per image, with metadata)

Folders are per person so a train/test split can be made BY PERSON later.
"""
import csv
import os
import re
import time
from datetime import datetime
from typing import Dict

import cv2
import numpy as np

FIELDS = ["file", "person", "session", "condition", "label", "eye", "ear", "timestamp"]


def _safe(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]", "_", text)


class SessionWriter:
    def __init__(self, root: str, person: str, condition: str):
        self.person = _safe(person)
        self.condition = _safe(condition)
        self.session = f"{datetime.now():%Y%m%d_%H%M%S}_{self.condition}"
        self.dir = os.path.join(root, self.person, self.session)
        for label in ("open", "closed"):
            os.makedirs(os.path.join(self.dir, label), exist_ok=True)

        self._file = open(os.path.join(self.dir, "manifest.csv"), "w", newline="")
        self._writer = csv.DictWriter(self._file, fieldnames=FIELDS)
        self._writer.writeheader()
        self._n = 0
        self.counts: Dict[str, int] = {"open": 0, "closed": 0}

    def save(self, label: str, eye: str, crop: np.ndarray, ear: float):
        self._n += 1
        name = f"{self._n:05d}_{eye}.png"
        cv2.imwrite(os.path.join(self.dir, label, name), crop)
        self._writer.writerow({
            "file": f"{label}/{name}", "person": self.person, "session": self.session,
            "condition": self.condition, "label": label, "eye": eye,
            "ear": f"{ear:.4f}", "timestamp": f"{time.time():.3f}",
        })
        self.counts[label] += 1

    def close(self):
        self._file.close()