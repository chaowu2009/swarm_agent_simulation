"""Prints what a robot does to the command line, one line per event. Settings:

LOG=1        turn it on (compose.yaml does)
LOG_PINGS=5  show one heartbeat per robot every 5 simulated seconds; 1 shows all, 0 hides them
LOG_THOUGHTS=1  show the model's reasoning while it is being written
"""
import os

ON = os.environ.get("LOG", "0") == "1"
PINGS = float(os.environ.get("LOG_PINGS") or 5)
THOUGHTS = os.environ.get("LOG_THOUGHTS", "1") == "1"


def line(robot, t, kind, text):
    if ON:
        print(f"[{t:7.1f} s] {robot:8} {kind:9} {' '.join(str(text).split())}", flush=True)


class Stream:
    """Collects streamed text and prints it in readable pieces as it arrives."""

    def __init__(self, robot, t):
        self.robot, self.t, self.buf = robot, t, ""

    def add(self, text):
        self.buf += text
        if len(self.buf) > 110 and self.buf[-1] in " .,;\n" or len(self.buf) > 200:
            self.flush()

    def flush(self):
        if self.buf.strip() and THOUGHTS:
            line(self.robot, self.t, "reasoning", self.buf)
        self.buf = ""
