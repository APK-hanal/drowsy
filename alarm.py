"""Sends alarm on/off to the Arduino over USB serial ('1' = on, '0' = off)."""
import time
from typing import Optional

import serial
import serial.tools.list_ports


class Alarm:
    def set(self, on: bool):
        pass

    def close(self):
        pass


class SerialAlarm(Alarm):
    """Sends a change immediately, and repeats the current state every `heartbeat` seconds
    so the Arduino knows the laptop is still alive (it silences itself after 2 s of nothing)."""

    def __init__(self, port: str, baud: int, heartbeat: float):
        self.heartbeat = heartbeat
        self._last = 0.0
        self._state: Optional[bool] = None       # nothing sent yet, so the first set() always sends
        self._ser = serial.Serial(port, baud, timeout=0.1)
        time.sleep(2)  # the Arduino resets when the port opens

    def set(self, on: bool):
        now = time.time()
        if on != self._state or now - self._last >= self.heartbeat:
            self._ser.write(b"1" if on else b"0")
            self._state = on
            self._last = now

    def close(self):
        try:
            self._ser.write(b"0")
            self._ser.close()
        except Exception:
            pass


def find_arduino() -> Optional[str]:
    for p in serial.tools.list_ports.comports():
        desc = f"{p.description} {p.manufacturer}".lower()
        if any(k in desc for k in ("arduino", "ch340", "usb serial", "acm")):
            return p.device
    return None


def make_alarm(use_arduino: bool, port: Optional[str], baud: int, heartbeat: float) -> Alarm:
    if not use_arduino:
        return Alarm()  # does nothing; the on-screen overlay is the only alert
    port = port or find_arduino()
    if not port:
        raise RuntimeError("No Arduino found. Pass --port, or use --no-arduino.")
    print(f"Connected to Arduino on {port}")
    return SerialAlarm(port, baud, heartbeat)