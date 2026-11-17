"""
Live viewer: your trained CNN and EAR side by side on the webcam.

    python3 cnn_live.py                         # newest model in train/runs, CNN decides
    python3 cnn_live.py --model path/to/model.pt
    python3 cnn_live.py --mode either --user apil   # alarm if CNN or EAR says closed
    python3 cnn_live.py --arduino               # also drive the buzzer (needs buzzer.ino uploaded)

Keys: q quit | m cycle mode | - / = lower / raise the CNN threshold
Modes: cnn, ear, either, both. The EAR modes need your calibration profile
(created by main.py --user NAME).
"""
import argparse
import os
import sys
import time

import cv2

import profiles
from alarm import make_alarm
from camera import Camera
from cnn_detector import MODES, CNNEyeState, LiveDecider, find_latest_model
from display import draw_eyes
from ear import average_ear
from eye_crops import extract_eye_crops
from tracker import FaceTracker

ROOT = os.path.dirname(os.path.abspath(__file__))
FONT = cv2.FONT_HERSHEY_SIMPLEX
GREEN, RED, YELLOW, WHITE, ORANGE = (0, 200, 0), (0, 0, 255), (0, 255, 255), (255, 255, 255), (0, 140, 255)
MODE_NAMES = {"cnn": "CNN only", "ear": "EAR only", "either": "either one", "both": "both must agree"}


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--model", help="path to model.pt (default: newest under train/runs)")
    ap.add_argument("--threshold", type=float, help="override the model's saved closed-probability cutoff")
    ap.add_argument("--mode", choices=MODES, default="cnn")
    ap.add_argument("--user", default="default", help="EAR calibration profile name")
    ap.add_argument("--ear-position", type=float, default=0.5, help="same meaning as threshold_position in config")
    ap.add_argument("--closed-seconds", type=float, default=1.0, help="eyes closed this long -> alarm")
    ap.add_argument("--smooth", type=int, default=5, help="frames to average the CNN output over")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--arduino", action="store_true", help="drive the Arduino buzzer")
    ap.add_argument("--port", help="Arduino serial port (auto-detected if omitted)")
    ap.add_argument("--profiles-dir", default=os.path.join(ROOT, "profiles"))
    ap.add_argument("--runs-dir", default=os.path.join(ROOT, "train", "runs"))
    return ap.parse_args(argv)


# --------------------------------------------------------------------------- drawing
def put(frame, text, org, scale=0.6, color=WHITE, thick=2):
    cv2.putText(frame, text, org, FONT, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)   # dark outline: readable on any background
    cv2.putText(frame, text, org, FONT, scale, color, thick, cv2.LINE_AA)


def draw_prob_bar(frame, x, y, w, h, prob, threshold):
    cv2.rectangle(frame, (x, y), (x + w, y + h), (90, 90, 90), 1)
    if prob is not None:
        fill = int(w * max(0.0, min(1.0, prob)))
        cv2.rectangle(frame, (x, y), (x + fill, y + h), RED if prob >= threshold else GREEN, -1)
    tx = x + int(w * threshold)
    cv2.line(frame, (tx, y - 4), (tx, y + h + 4), YELLOW, 2)     # the decision threshold


def paste_previews(frame, crops):
    """Shows exactly what the CNN is looking at, top-right."""
    h, w = frame.shape[:2]
    x = w - 10
    for name in ("right", "left"):
        crop = crops.get(name)
        if crop is None:
            continue
        thumb = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
        th, tw = thumb.shape[:2]
        x -= tw
        if x < 0 or th + 10 > h:
            break
        frame[10:10 + th, x:x + tw] = thumb
        x -= 10


def draw_overlay(frame, d, decider, ear, closed_seconds, fps):
    h, w = frame.shape[:2]
    if d.alarm:
        put(frame, "WAKE UP!", (20, 50), 1.4, RED, 4)
        cv2.rectangle(frame, (0, 0), (w - 1, h - 1), RED, 12)
    elif d.combined_closed and d.closed_for > 0:
        put(frame, f"Eyes closed {d.closed_for:.1f}s / {closed_seconds:.1f}s", (20, 50), 0.9, ORANGE, 3)
    else:
        put(frame, "Awake", (20, 50), 1.3, GREEN, 3)
    put(frame, f"mode: {MODE_NAMES[decider.mode]}", (20, 80), 0.55, WHITE, 1)

    # CNN line
    if d.cnn_prob is None:
        put(frame, "CNN  can't see eyes -> CLOSED", (20, 112), 0.55, ORANGE, 1)
    else:
        put(frame, f"CNN  closed-prob {d.cnn_prob:.2f}  -> {'CLOSED' if d.cnn_closed else 'OPEN'}",
            (20, 112), 0.55, RED if d.cnn_closed else GREEN, 1)
    draw_prob_bar(frame, 20, 122, 260, 12, d.cnn_prob, decider.cnn_threshold)

    # EAR line
    if decider.ear_threshold is None:
        put(frame, "EAR  (no profile)" if ear is None else f"EAR  {ear:.2f}  (no profile)", (20, 165), 0.55, WHITE, 1)
    elif ear is None:
        put(frame, "EAR  no face -> CLOSED", (20, 165), 0.55, ORANGE, 1)
    else:
        put(frame, f"EAR  {ear:.2f} (thr {decider.ear_threshold:.2f})  -> {'CLOSED' if d.ear_closed else 'OPEN'}",
            (20, 165), 0.55, RED if d.ear_closed else GREEN, 1)

    if d.disagree:
        put(frame, "CNN and EAR disagree", (20, 195), 0.6, YELLOW, 2)

    put(frame, f"{fps:.0f} fps | cnn threshold {decider.cnn_threshold:.2f} | q quit  m mode  -/= threshold",
        (10, h - 12), 0.45, WHITE, 1)


# --------------------------------------------------------------------------- main
def main(argv=None, clock=time.time):
    args = parse_args(argv)

    profile = profiles.load(args.profiles_dir, args.user)
    ear_threshold = profile.threshold(args.ear_position) if profile else None
    if args.mode != "cnn" and profile is None:
        sys.exit(f"Mode '{args.mode}' needs an EAR calibration profile for user '{args.user}'.\n"
                 f"Create one with: python3 main.py --user {args.user}")

    model_path = args.model or find_latest_model(args.runs_dir)
    if not model_path or not os.path.isfile(model_path):
        sys.exit("No trained model found. Train one first, e.g.: python3 train/train.py --demo --epochs 15")
    cnn = CNNEyeState(model_path, args.threshold)
    print(f"Loaded {model_path}\n  {cnn.describe()}")
    print("EAR profile:", f"'{args.user}' loaded" if profile else "none (EAR modes unavailable)")

    alarm = make_alarm(args.arduino, args.port, 9600, 0.4)      # does nothing unless --arduino
    camera = Camera(args.camera)
    tracker = FaceTracker()
    decider = LiveDecider(args.mode, cnn.threshold, args.closed_seconds, args.smooth, ear_threshold)

    last, fps = None, 0.0
    try:
        while True:
            frame = camera.read()
            if frame is None:
                break
            now = clock()
            if last is not None and now > last:
                inst = 1.0 / (now - last)
                fps = inst if fps == 0 else 0.9 * fps + 0.1 * inst
            last = now

            landmarks = tracker.detect(frame)
            face = landmarks is not None
            ear = average_ear(landmarks) if face else None
            crops = extract_eye_crops(frame, landmarks) if face else {}
            prob = cnn.closed_probability(crops)

            d = decider.update(prob, face, ear, now)
            alarm.set(d.alarm)

            if face:
                draw_eyes(frame, landmarks)
            paste_previews(frame, crops)
            draw_overlay(frame, d, decider, ear, args.closed_seconds, fps)
            cv2.imshow("CNN live (q quit, m mode, -/= threshold)", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("m"):
                decider.cycle_mode()
            if key in (ord("="), ord("+")):
                decider.cnn_threshold = min(0.95, decider.cnn_threshold + 0.05)
            if key == ord("-"):
                decider.cnn_threshold = max(0.05, decider.cnn_threshold - 0.05)
    finally:
        alarm.close()
        camera.release()
        cv2.destroyAllWindows()
    return decider


if __name__ == "__main__":
    main()