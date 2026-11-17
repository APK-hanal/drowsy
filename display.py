"""Everything drawn on the video window."""
import cv2

import indices


def draw_eyes(frame, landmarks):
    for i in indices.RIGHT_EYE + indices.LEFT_EYE:
        cv2.circle(frame, tuple(landmarks[i].astype(int)), 2, (0, 255, 0), -1)


def _bar(frame, x, y, w, h, fraction, color):
    cv2.rectangle(frame, (x, y), (x + w, y + h), (80, 80, 80), 1)
    cv2.rectangle(frame, (x, y), (x + int(w * max(0.0, min(1.0, fraction))), y + h), color, -1)


def draw_calibration(frame, prompt, progress, notice=""):
    cv2.putText(frame, "CALIBRATING", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
    cv2.putText(frame, prompt, (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    _bar(frame, 20, 100, 300, 14, progress, (0, 255, 255))
    if notice:
        cv2.putText(frame, notice[:70], (20, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)


def draw_status(frame, status, ear, threshold):
    h, w = frame.shape[:2]
    if status.alarm:
        cv2.putText(frame, "WAKE UP!", (20, 55), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 4)
        cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (0, 0, 255), 12)
    else:
        cv2.putText(frame, "Awake", (20, 55), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 200, 0), 3)

    if ear is not None:
        cv2.putText(frame, f"EAR {ear:.2f}   threshold {threshold:.2f}", (20, h - 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        # EAR bar with a marker at the threshold
        scale = max(threshold * 2.5, 0.01)
        _bar(frame, 20, h - 30, 300, 12, ear / scale, (0, 200, 0) if ear >= threshold else (0, 0, 255))
        tx = 20 + int(300 * threshold / scale)
        cv2.line(frame, (tx, h - 34), (tx, h - 14), (255, 255, 0), 2)
