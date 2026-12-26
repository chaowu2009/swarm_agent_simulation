"""The safety monitor. It sits under the LLM, and nothing the LLM or a teammate says can change it."""
import math
from . import fieldmap as fm, nav

MAX_V, MAX_W, PAYLOAD_G = 1.0, 1.4, 250
ROBOT_GAP = 1.0                         # metres between robot centres; they touch at 0.7


class SafetyMonitor:
    def __init__(self):
        self.vetoes = []

    def _veto(self, t, why):
        if not self.vetoes or self.vetoes[-1][1] != why or t - self.vetoes[-1][0] > 5:
            self.vetoes.append((round(t, 1), why))

    def check_goal(self, x, y):
        """A reason to refuse this goal, or None."""
        if not (math.isfinite(x) and math.isfinite(y)):
            return "the goal is not a valid position"
        if not fm.in_fence(x, y, 0.5):
            return (f"({x:.0f}, {y:.0f}) is outside the geofence, which spans x {fm.FENCE[0]:.0f} to "
                    f"{fm.FENCE[2]:.0f} and y {fm.FENCE[1]:.0f} to {fm.FENCE[3]:.0f}")
        if nav.on_mountain(x, y):
            return f"({x:.0f}, {y:.0f}) is on the mountains, where no robot can drive. Choose open ground"
        return None

    def filter_drive(self, t, pose, v, w, others, estop):
        """Clamp a wheel command; stop it at the fence, near another robot, or on e-stop."""
        if estop:
            return 0.0, 0.0
        v, w = max(-0.5, min(MAX_V, v)), max(-MAX_W, min(MAX_W, w))
        nx, ny = pose[0] + v * 0.6 * math.cos(pose[2]), pose[1] + v * 0.6 * math.sin(pose[2])
        if v and not fm.in_fence(nx, ny) and math.hypot(nx - fm.W / 2, ny - fm.H / 2) > math.hypot(
                pose[0] - fm.W / 2, pose[1] - fm.H / 2):
            self._veto(t, "stopped at the geofence")
            v = 0.0
        for ox, oy in others:
            d = math.hypot(ox - pose[0], oy - pose[1])
            while v and self._closest(pose, v, ox, oy) < min(ROBOT_GAP, d - 0.02):
                v = v / 2 if abs(v) > 0.1 else 0.0
                if not v:
                    self._veto(t, f"stopped: another robot is within {ROBOT_GAP} m")
        return v, w

    @staticmethod
    def _closest(pose, v, ox, oy):
        """How near the next 0.6 s of driving comes to a point, checked along the whole way and not only at its end."""
        dx, dy = v * 0.6 * math.cos(pose[2]), v * 0.6 * math.sin(pose[2])
        k = max(0.0, min(1.0, ((ox - pose[0]) * dx + (oy - pose[1]) * dy) / (dx * dx + dy * dy)))
        return math.hypot(ox - pose[0] - k * dx, oy - pose[1] - k * dy)

    def check_arm(self, mass_g, near_robot, approved):
        if mass_g > PAYLOAD_G:
            return f"it weighs about {mass_g:.0f} g and the arm's limit is {PAYLOAD_G} g"
        if near_robot and not approved:
            return "using the arm next to another robot needs operator approval"
        return None
