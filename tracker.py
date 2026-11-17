"""Finds the face in a frame and returns its landmarks as pixel coordinates."""
import os
import time
import urllib.request
from typing import Optional

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
             "face_landmarker/float16/1/face_landmarker.task")
MODEL_PATH = os.path.join(os.path.dirname((os.path.abspath(__file__))),
                          "face_landmarker.task")


def _ensure_model():
    if not os.path.exists(MODEL_PATH):
        print("Downloading face model (one time, ~4 MB)...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)


class FaceTracker:
    def __init__(self):
        _ensure_model()
        self._landmarker = vision.FaceLandmarker.create_from_options(
            vision.FaceLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
                running_mode=vision.RunningMode.VIDEO,
                num_faces=1,
            )
        )
        self._t0 = time.time()

    def detect(self, frame_bgr) -> Optional[np.ndarray]:
        """Returns an (N, 2) array of landmark pixel positions, or None if no face."""
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        result = self._landmarker.detect_for_video(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb),
            int((time.time() - self._t0) * 1000),
        )
        if not result.face_landmarks:
            return None
        return np.array([(p.x * w, p.y * h) for p in result.face_landmarks[0]])
