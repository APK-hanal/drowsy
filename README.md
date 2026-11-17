# Drowsiness detector (EAR + per-person calibration)

```
drowsiness_detector/
├── main.py            entry point: ties everything together
├── requirements.txt
├── arduino/buzzer.ino upload to the Arduino
├── drowsy/
│   ├── config.py      every tunable number in one place
│   ├── indices.py     which face landmarks make up the eyes
│   ├── camera.py      webcam capture
│   ├── tracker.py     finds face landmarks (MediaPipe)
│   ├── ear.py         the Eye Aspect Ratio formula
│   ├── calibration.py measures YOUR open-eye and closed-eye EAR
│   ├── profiles.py    saves/loads each person's calibration (JSON)
│   ├── detector.py    "eyes closed long enough?" -> alarm decision
│   ├── alarm.py       sends on/off to the Arduino
│   └── display.py     on-screen overlay
└── tests/test_drowsy.py
```

## Data flow (one frame)
camera -> tracker (landmarks) -> ear (one number) -> detector (alarm yes/no) -> alarm (buzzer)
Calibration sits beside the detector: it produces the profile the detector's threshold comes from.

## Formula
EAR = ( ||p2 - p6|| + ||p3 - p5|| ) / ( 2 * ||p1 - p4|| )

## Calibration (per person)
1. Open phase: look at the screen, eyes open (~4 s)  -> your open EAR
2. Closed phase: close your eyes and keep them closed (~3 s) -> your closed EAR
3. threshold = closed + 0.5 * (open - closed)   (set `threshold_position` in config.py)
Saved to profiles/<name>.json and reused next time.

## Run
1. Wire buzzer + to pin 8, - to GND; upload arduino/buzzer.ino
2. pip install -r requirements.txt
3. python main.py --user alice          (first time: calibrates; later: loads profile)
   python main.py --user alice --recalibrate
   python main.py --no-arduino          (test without hardware)
   python main.py --port COM3           (if the Arduino is not auto-detected)
Keys: q quit, c recalibrate.

Tests: python -m unittest discover tests
