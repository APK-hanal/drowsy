import cv2


class Camera:
    def __init__(self, index: int = 0):
        self.cap = cv2.VideoCapture(index)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open camera {index}.")

    def read(self):
        """Returns a mirrored BGR frame, or None if the read failed."""
        ok, frame = self.cap.read()
        return cv2.flip(frame, 1) if ok else None

    def release(self):
        self.cap.release()
