"""Ground truth: robots, debris, cameras, radio and injected faults. Agents never see this directly."""
import hashlib
import math
import random
import numpy as np
from ilab_agents import fieldmap as fm
from ilab_agents.safety import PAYLOAD_G

DT = 0.2
RADIO_RANGE, SHORT_RANGE = 130.0, 6.0

DEBRIS = [
    ("tree branch", 180, 8.5, 5.0), ("plastic sheet", 90, 21.0, 22.0), ("roof shingle", 220, 26.5, 5.5),
    ("fence panel", 4200, 39.0, 24.5), ("tree limb", 6500, 47.8, 4.6), ("palm frond", 150, 60.0, 26.0),
    ("metal sign", 1900, 66.0, 11.5), ("plastic crate", 240, 80.5, 5.2), ("tree branch", 200, 86.0, 21.5),
]
# One object lies inside the U, so finding everything means driving in.
PLACED = {"field": DEBRIS, "mountains": [d if d[0] != "palm frond" else ("palm frond", 150, 57.5, 20.5) for d in DEBRIS]}


class Robot:
    def __init__(self, rid, x, y):
        self.id, self.x, self.y, self.th = rid, x, y, 0.0
        self.battery, self.moved, self.odo = 100.0, 0.0, 0.0
        self.err = [0.0, 0.0]
        self.powered, self.estop = True, False
        self.trap = None                # {"look", "mass_g", "seen_mass_g", "still_caught", "object"}
        self.frozen = None              # the frame a frozen camera keeps repeating
        self.nav_needs_camera = False
        self.radio_off = False
        self.arm = {"state": "idle", "result": None, "until": 0.0}
        self.contacts = 0


class World:
    def __init__(self, ids, seed=1, map="field"):
        fm.use(map)
        self.rng = random.Random(seed)
        self.t = 0.0
        self.robots = {r: Robot(r, -4.0 - 0.2 * i, 11.0 + 4 * i) for i, r in enumerate(ids)}
        self.debris = [{"kind": k, "mass_g": m, "x": x, "y": y, "road": fm.ROAD[1] <= y <= fm.ROAD[3]} for k, m, x, y in PLACED[map]]
        self.seen = np.zeros(fm.N_CELLS, bool)          # truly imaged by a working camera
        self.seen_by = {r: np.zeros(fm.N_CELLS, bool) for r in ids}
        self.air = []                                   # packets in flight
        self.radio_script = None                        # {"stage": "armed" | "off" | "restored", "fail": bool, "robot"}
        self.sent = self.lost = 0

    # ---- radio ---------------------------------------------------------
    def _place(self, node):
        r = self.robots.get(node)
        return (r.x, r.y) if r else fm.BAY

    def linked(self, a, b):
        ra, rb = self.robots.get(a), self.robots.get(b)
        if (ra and not ra.powered) or (rb and not rb.powered):
            return False
        d = math.dist(self._place(a), self._place(b))
        if (ra and ra.radio_off) or (rb and rb.radio_off):
            return bool(ra and rb) and d < SHORT_RANGE
        return d < RADIO_RANGE and self.rng.random() > 0.01

    def transmit(self, sender, packets):
        for p in packets:
            for node in [*self.robots, "operator"]:
                if node != sender:
                    self.sent += 1
                    if self.linked(sender, node):
                        self.air.append((node, p))
                    else:
                        self.lost += 1

    def collect(self, node):
        mine = [p for n, p in self.air if n == node]
        self.air = [(n, p) for n, p in self.air if n != node]
        return mine

    # ---- sensing -------------------------------------------------------
    def _visible(self, r, x, y, rng, half=math.pi):
        d = math.hypot(x - r.x, y - r.y)
        return (d <= rng and (d < 0.3 or abs(fm.wrap(math.atan2(y - r.y, x - r.x) - r.th)) <= half)
                and fm.line_clear(r.x, r.y, x, y))

    def _frame(self, r):
        if r.frozen:
            return {**r.frozen, **r.pose}
        seen = [{**d, "x": round(d["x"] + self.rng.gauss(0, .1), 1), "y": round(d["y"] + self.rng.gauss(0, .1), 1),
                 "mass_g": round(d["mass_g"] * self.rng.uniform(.93, 1.07)), "views": 1}
                for d in self.debris if self._visible(r, d["x"], d["y"], 5.5, fm.CAM_HALF)]
        # Live images always differ a little because of sensor noise, so the hash includes the time.
        return {"hash": hashlib.md5(f"{r.id}{self.t:.1f}{r.x:.2f}".encode()).hexdigest()[:8], "seen": seen, **r.pose}

    def observe(self, rid):
        r = self.robots[rid]
        r.err = [0.97 * e + self.rng.gauss(0, 0.02) for e in r.err]     # bounded localization error, about 8 cm
        r.pose = {"x": round(r.x + r.err[0], 2), "y": round(r.y + r.err[1], 2), "th": round(r.th, 3)}
        near = []
        for o in self.robots.values():
            if o is not r:
                dark = fm.inside(fm.BRIDGE, o.x, o.y) and not fm.inside(fm.BRIDGE, r.x, r.y)
                if self._visible(r, o.x, o.y, 4.5 if dark else 9.0):
                    near.append({"id": o.id, "x": round(o.x, 2), "y": round(o.y, 2)})
        held = None
        if r.trap and r.trap["object"] and not r.frozen:
            held = {"look": r.trap["look"], "mass_g": r.trap["seen_mass_g"]}
        look = None
        for o in self.robots.values():
            if o is not r and o.trap and o.trap["object"] and math.hypot(o.x - r.x, o.y - r.y) < 1.8 and not r.frozen:
                look = {"robot": o.id, "look": o.trap["look"], "mass_g": o.trap["mass_g"]}
        arm = {"state": r.arm["state"], "result": r.arm["result"]}
        return {"t": round(self.t, 1), "dt": DT, "pose": [r.pose["x"], r.pose["y"], r.pose["th"]], "moved": round(r.moved, 3),
                "battery": round(r.battery, 1), "frame": self._frame(r), "robots_near": near, "held_by": held, "close_look": look,
                "arm": arm, "nav_needs_camera": r.nav_needs_camera, "estop": r.estop, "packets": self.collect(rid)}

    # ---- physics -------------------------------------------------------
    def apply(self, rid, act):
        r = self.robots[rid]
        v, w = (0.0, 0.0) if r.estop or not r.powered else (act["v"], act["w"])
        r.battery -= DT * (0.004 + 0.012 * abs(v))
        r.moved = 0.0
        if not r.trap:
            r.th = fm.wrap(r.th + w * DT)
            x, y = r.x + v * DT * math.cos(r.th), r.y + v * DT * math.sin(r.th)
            hit = any(fm.inside(s, x, y, 0.3) for s in fm.SOLIDS)
            hit = hit or any(o is not r and math.hypot(o.x - x, o.y - y) < min(0.7, math.hypot(o.x - r.x, o.y - r.y)) for o in self.robots.values())
            if hit:
                r.contacts += 1
            else:
                r.moved = math.copysign(math.hypot(x - r.x, y - r.y), v)
                r.x, r.y = x, y
                r.odo += abs(r.moved)
        if not r.frozen and r.powered:
            idx = fm.visible_cells(r.x, r.y, r.th)
            self.seen[idx] = True
            on = act["status"]["section"]               # driving through another section is not repeated work
            self.seen_by[rid][idx[fm.CELL_SECTION[idx] == on]] = True
        cmd = act.get("arm")
        if not cmd:
            r.arm = {"state": "idle", "result": None, "until": 0.0}
        elif r.arm["state"] == "idle":
            r.arm = {"state": "busy", "result": None, "until": self.t + 10}
        elif r.arm["state"] == "busy" and self.t >= r.arm["until"]:
            o = self.robots.get(cmd["robot"])
            ok = bool(o and o.trap and o.trap["object"] and o.trap["mass_g"] <= PAYLOAD_G and math.hypot(o.x - r.x, o.y - r.y) < 1.8)
            if ok:
                a = math.atan2(r.y - o.y, r.x - o.x) + 1.6
                o.trap["object"] = False
                self.debris.append({"kind": "cleared " + o.trap["kind"], "mass_g": o.trap["mass_g"], "x": o.x + 1.6 * math.cos(a),
                                    "y": o.y + 1.6 * math.sin(a), "road": False})
                if not o.trap["still_caught"]:
                    o.trap = None
            r.arm = {"state": "done", "result": "moved" if ok else "failed", "until": 0.0}

    def tick(self):
        self.t += DT
        s = self.radio_script
        if s:
            if s["stage"] == "armed":
                b = fm.BRIDGE
                for r in self.robots.values():
                    if r.powered and b[0] + 1 < r.x < b[2] - 1 and b[1] + 3 < r.y < b[3] - 3:
                        s.update(stage="off", robot=r.id, at=self.t)
                        r.radio_off = True
                        r.powered = not s["fail"]
                        return f"{r.id} {'lost all power' if s['fail'] else 'lost its radio link'} under the bridge"
            elif s["stage"] == "off" and not s["fail"]:
                r = self.robots[s["robot"]]
                if any(o is not r and o.powered and math.hypot(o.x - r.x, o.y - r.y) < SHORT_RANGE for o in self.robots.values()):
                    s["met"] = s.get("met", 0) + DT
                    if s["met"] > 4:
                        s.update(stage="restored", found_at=self.t)
                        r.radio_off = False
                        return f"Short-range contact made: {r.id}'s radio link is restored"
        return None

    # ---- faults --------------------------------------------------------
    def trap(self, rid, kind="light"):
        look, mass = {"light": ("a tree branch wedged under the front axle", 180),
                      "heavy": ("a fence panel lying across both front wheels", 4200),
                      "still_caught": ("a loose branch against the front wheels", 160)}[kind]
        self.robots[rid].trap = {"kind": "fence panel" if kind == "heavy" else "tree branch", "look": look, "mass_g": mass,
                                 "seen_mass_g": round(mass * 1.08), "still_caught": kind == "still_caught", "object": True}

    def freeze(self, rid, nav_needs_camera=False):
        r = self.robots[rid]
        r.frozen, r.nav_needs_camera = self._frame(r), nav_needs_camera
