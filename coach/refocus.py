"""Opt-in recovery for unattended TFT. Never send game input from this path."""
import json
import re
import subprocess
import time

from coach.config import VISION_BIN


def output(*args):
    return subprocess.check_output(args, text=True, stderr=subprocess.DEVNULL, timeout=2)


class Refocus:
    def __init__(self):
        self.next_check = 0

    def attempt(self, wid):
        now = time.monotonic()
        if not wid or now < self.next_check:
            return False
        self.next_check = now + 5
        try:
            windows = json.loads(output(str(VISION_BIN), "list-windows"))["windows"]
            games = [w["id"] for w in windows if w.get("is_tft_candidate")
                     and w.get("owner") == "TFTClient-Mac-Shipping"]
            if games != [wid]:
                return False
            pid = output("/usr/bin/pgrep", "-x", "TFTClient-Mac-Shipping").strip()
            if not pid.isdecimal():
                return False
            idle = re.search(r'"HIDIdleTime"\s*=\s*(\d+)', output("/usr/sbin/ioreg", "-c", "IOHIDSystem", "-d", "1", "-r"))
            if not idle or int(idle[1]) < 15_000_000_000:
                return False
            self.next_check = now + 30
            output("/usr/bin/osascript", "-e",
                   f'tell application "System Events" to set frontmost of first process whose unix id is {int(pid)} to true')
            return True
        except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError):
            return False
