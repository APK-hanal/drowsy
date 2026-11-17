"""
Records labelled eye images for training a CNN.

For each round you are told to keep your eyes OPEN, then CLOSED. The label comes
from the instruction, so nothing has to be labelled by hand.

    python3 collect_data.py --person alice --condition normal
    python3 collect_data.py --person alice --condition glasses
    python3 collect_data.py --person alice --condition dim
    python3 collect_data.py --person alice --condition lookdown   # eyes OPEN while looking down

Controls: SPACE start, q quit (what was recorded so far is kept).
Beeps:    HIGH beep = open your eyes, LOW beep = close them.
Only small grayscale eye crops are saved, never your full face.
"""
import argparse
import os
import time

import cv2

from camera import Camera
from cues import Beeper
from dataset import SessionWriter
from display import draw_eyes
from ear import average_ear
from eye_crops import extract_eye_crops
from tracker import FaceTracker

ROOT = os.path.dirname(os.path.abspath(__file__))

SETTLE_SECONDS = 3.0   # at the start of each phase: nothing saved (time to react)
OPEN_SECONDS = 5.0     # recorded with eyes open
CLOSED_SECONDS = 5.0   # recorded with eyes closed

GREEN, RED, YELLOW, WHITE = (0, 200, 0), (0, 0, 255), (0, 255, 255), (255, 255, 255)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--person", required=True, help="name/ID of the person being recorded")
    ap.add_argument("--condition", default="normal",
                    help="free-text tag: normal, glasses, dim, turned, lookdown ...")
    ap.add_argument("--rounds", type=int, default=3, help="open+closed rounds to record")
    ap.add_argument("--every", type=int, default=3,
                    help="save every Nth frame (frames in a row are near-duplicates)")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(ROOT, "data"))
    return ap.parse_args()


def paste_previews(frame, crops):
    """Shows what is being saved in the top-right corner, so you can check the crops."""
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


def put(frame, text, y, scale, color, thick=2):
    cv2.putText(frame, text, (20, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick)


def main():
    args = parse_args()
    plan = [("open", OPEN_SECONDS), ("closed", CLOSED_SECONDS)] * args.rounds

    camera = Camera(args.camera)
    tracker = FaceTracker()
    writer = SessionWriter(args.out, args.person, args.condition)
    print(f"Saving to {writer.dir}")

    state = "waiting"            # waiting -> running -> finished
    phase_idx, phase_start, frame_count = 0, 0.0, 0

    try:
        while True:
            frame = camera.read()
            if frame is None:
                break
            now = time.time()

            landmarks = tracker.detect(frame)
            ear = average_ear(landmarks) if landmarks is not None else None
            crops = extract_eye_crops(frame, landmarks) if landmarks is not None else {}
            if landmarks is not None:
                draw_eyes(frame, landmarks)
            paste_previews(frame, crops)

            face_ok = ear is not None and len(crops) == 2

            if state == "waiting":
                put(frame, f"{args.person} / {args.condition}", 40, 0.8, WHITE)
                put(frame, "Press SPACE to start", 85, 1.0, YELLOW, 3)
                put(frame, "HIGH beep = open eyes, LOW beep = close eyes", 120, 0.6, WHITE)

            elif state == "running":
                label, duration = plan[phase_idx]
                t = now - phase_start
                recording = t >= SETTLE_SECONDS
                color = GREEN if label == "open" else RED

                if recording and face_ok:
                    frame_count += 1
                    if frame_count % args.every == 0:
                        for eye, crop in crops.items():
                            writer.save(label, eye, crop, ear)

                remaining = max(0.0, SETTLE_SECONDS + duration - t)
                put(frame, f"Round {phase_idx // 2 + 1}/{args.rounds}", 35, 0.7, WHITE)
                put(frame, ("RECORDING: " if recording else "GET READY: ")
                    + f"eyes {label.upper()}", 80, 1.0, color if recording else YELLOW, 3)
                put(frame, f"{remaining:.1f}s", 120, 0.8, WHITE)
                if not face_ok:
                    put(frame, "No face / eyes not visible!", 160, 0.8, RED)

                if t >= SETTLE_SECONDS + duration:        # phase over
                    phase_idx += 1
                    frame_count = 0
                    if phase_idx >= len(plan):
                        state = "finished"
                        Beeper(True)                          # open your eyes
                    else:
                        phase_start = now
                        Beeper(plan[phase_idx][0] == "open")

            else:  # finished
                put(frame, "DONE - you can open your eyes", 60, 1.0, GREEN, 3)
                put(frame, f"open: {writer.counts['open']}   closed: {writer.counts['closed']}",
                    100, 0.8, WHITE)
                put(frame, "Press q to quit", 135, 0.7, WHITE)

            put(frame, f"saved: open {writer.counts['open']} | closed {writer.counts['closed']}",
                frame.shape[0] - 15, 0.5, WHITE, 1)

            cv2.imshow("Data collection", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord(" ") and state == "waiting":
                state, phase_idx, phase_start, frame_count = "running", 0, time.time(), 0
                Beeper(True)
    finally:
        writer.close()
        camera.release()
        cv2.destroyAllWindows()

    c = writer.counts
    print(f"Saved {c['open']} open and {c['closed']} closed crops to {writer.dir}")
    if min(c.values()) == 0 or max(c.values()) > 1.5 * min(c.values()):
        print("Warning: classes are unbalanced. Record another session.")


if __name__ == "__main__":
    main()