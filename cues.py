"""Audio cues for data collection.
HIGH beep = open your eyes, LOW beep = close your eyes.

Plays on the Arduino buzzer if one is connected, otherwise on the laptop speaker.
"""
import subprocess
import sys
import time
from typing import Optional

import serial

from alarm import find_arduino


def _laptop_beep(high: bool):
    try:
        if sys.platform.startswith("win"):
            import winsound
            winsound.Beep(1200 if high else 600, 150)
        elif sys.platform == "darwin":
            sound = "Ping" if high else "Basso"
            subprocess.Popen(["afplay", f"/System/Library/Sounds/{sound}.aiff"],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:
            sys.stdout.write("\a")   # terminal bell; may be silent on some Linux setups
            sys.stdout.flush()
    except Exception:
        pass


class Beeper:
    def __init__(self, use_arduino: bool = True, port: Optional[str] = None, baud: int = 9600):
        self._ser = None
        if not use_arduino:
            return
        port = port or find_arduino()
        if not port:
            print("No Arduino found; beeps will play on the laptop speaker.")
            return
        try:
            self._ser = serial.Serial(port, baud, timeout=0.1)
            time.sleep(2)   # the Arduino restarts when the port opens
            print(f"Beeps will play on the Arduino buzzer ({port}).")
        except serial.SerialException as err:
            print(f"Could not open {port} ({err}); beeps will play on the laptop speaker.")

    def beep(self, high: bool):
        if self._ser is not None:
            try:
                self._ser.write(b"H" if high else b"L")
                return
            except serial.SerialException:
                self._ser = None   # connection lost -> fall back to the laptop speaker
        _laptop_beep(high)

    def close(self):
        if self._ser is not None:
            try:
                self._ser.close()
            except Exception:
                pass