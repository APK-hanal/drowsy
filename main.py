"""
Drowsiness detector: webcam -> Eye Aspect Ratio -> alarm.

    python main.py --user alice
    python main.py --user alice --recalibrate
    python main.py --no-arduino
Keys: q quit, c recalibrate
"""
import argparse
import time

import cv2
import profiles
from alarm import make_alarm
from calibration import CalibrationError, Calibrator
from camera import Camera
from config import Config
from detector import Detector
from display import draw_calibration, draw_eyes, draw_status
from ear import average_ear
from tracker import FaceTracker


def parse_args() -> Config:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", default="default", help="profile name (one per person)")
    ap.add_argument("--recalibrate", action="store_true")
    ap.add_argument("--port")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--no-arduino", action="store_true")
    a = ap.parse_args()
    return Config(user=a.user, recalibrate=a.recalibrate, port=a.port,
                  camera_index=a.camera, use_arduino=not a.no_arduino)


def main():
    cfg = parse_args()
    alarm = make_alarm(cfg.use_arduino, cfg.port, cfg.baud, cfg.heartbeat_seconds)
    camera = Camera(cfg.camera_index)
    tracker = FaceTracker()

    # Use the saved profile if there is one, otherwise calibrate first.
    profile = None 
    detector = Detector(cfg, profile) if profile else None
    calibrator = None if profile else Calibrator(cfg)
    if profile:
        print(f"Loaded profile '{cfg.user}': open={profile.ear_open:.3f} closed={profile.ear_closed:.3f}")
    notice = ""

    try:
        while True:
            frame = camera.read()
            if frame is None:
                break
            now = time.time()

            landmarks = tracker.detect(frame)
            ear = average_ear(landmarks) if landmarks is not None else None
            if landmarks is not None:
                draw_eyes(frame, landmarks)

            if detector is None:
                # --- calibration mode ---
                finished = calibrator.update(ear, now)
                draw_calibration(frame, calibrator.prompt, calibrator.progress(now), notice)
                if finished:
                    try:
                        profile = calibrator.result(cfg.user)
                        path = profiles.save(cfg.profiles_dir, profile)
                        detector = Detector(cfg, profile)
                        notice = ""
                        print(f"Calibrated: open={profile.ear_open:.3f} "
                              f"closed={profile.ear_closed:.3f} -> saved to {path}")
                    except CalibrationError as err:
                        notice = str(err)
                        print(notice)
                        calibrator = Calibrator(cfg)
            else:
                # --- detection mode ---
                status = detector.update(ear, now)
                alarm.set(status.alarm)
                draw_status(frame, status, ear, detector.threshold)

            cv2.imshow("Drowsiness detector (q quit, c recalibrate)", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("c"):
                detector, calibrator, notice = None, Calibrator(cfg), ""
                alarm.set(False)
    finally:
        alarm.close()
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
