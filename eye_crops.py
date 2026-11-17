"""Cuts a small, standardised grayscale image of each eye out of a video frame.

Both eyes are made to look the same way (outer corner on the left), so one
model can later be trained on left and right eyes together.
"""
from typing import Dict, Optional

import cv2
import numpy as np

import indices

CROP_SIZE = 96      # saved image is CROP_SIZE x CROP_SIZE pixels
MARGIN = 1.8        # crop side = eye width * MARGIN (eye plus a little skin/brow)
MIN_SIDE_PX = 24    # eye too small in the frame (person too far away) -> skip


def _crop_eye(gray: np.ndarray, eye_pts: np.ndarray) -> Optional[np.ndarray]:
    center = eye_pts.mean(axis=0)
    eye_width = np.linalg.norm(eye_pts[0] - eye_pts[3])
    side = int(round(eye_width * MARGIN))
    if side < MIN_SIDE_PX:
        return None

    h, w = gray.shape
    x0 = int(round(center[0] - side / 2))
    y0 = int(round(center[1] - side / 2))
    x1, y1 = x0 + side, y0 + side
    if x0 < 0 or y0 < 0 or x1 > w or y1 > h:   # eye too close to the frame edge
        return None

    crop = gray[y0:y1, x0:x1]
    # p1 is the outer corner, p4 the inner corner. Flip so the outer corner
    # is always on the left of the saved image.
    if eye_pts[0][0] > eye_pts[3][0]:
        crop = cv2.flip(crop, 1)
    return cv2.resize(crop, (CROP_SIZE, CROP_SIZE), interpolation=cv2.INTER_AREA)


def extract_eye_crops(frame_bgr: np.ndarray, landmarks: np.ndarray) -> Dict[str, np.ndarray]:
    """Returns {"right": crop, "left": crop}; an eye is left out if it can't be cropped."""
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    crops = {}
    for name, idx in (("right", indices.RIGHT_EYE), ("left", indices.LEFT_EYE)):
        crop = _crop_eye(gray, landmarks[idx])
        if crop is not None:
            crops[name] = crop
    return crops