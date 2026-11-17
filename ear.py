"""The Eye Aspect Ratio (Soukupova & Cech, 2016)."""
import numpy as np

import indices


def eye_aspect_ratio(eye: np.ndarray) -> float:
    """
        EAR = ( ||p2 - p6|| + ||p3 - p5|| ) / ( 2 * ||p1 - p4|| )

    `eye` is a (6, 2) array of points p1..p6.
    Top part: the two vertical eyelid gaps. Bottom part: the eye's width.
    Dividing by width makes the number independent of how far you sit from the camera.
    Eye open: roughly 0.25-0.35. Eye closed: drops towards 0.
    """
    vertical_1 = np.linalg.norm(eye[1] - eye[5])
    vertical_2 = np.linalg.norm(eye[2] - eye[4])
    horizontal = np.linalg.norm(eye[0] - eye[3])
    return float((vertical_1 + vertical_2) / (2.0 * horizontal + 1e-9))


def average_ear(landmarks: np.ndarray) -> float:
    """Average of both eyes (less noisy than either eye alone)."""
    right = eye_aspect_ratio(landmarks[indices.RIGHT_EYE])
    left = eye_aspect_ratio(landmarks[indices.LEFT_EYE])
    return (right + left) / 2.0
