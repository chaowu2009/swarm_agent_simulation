"""One vehicle's agent. The LLM decides; this file senses, remembers, and carries out what it decided.

The agent only sees step(observation) -> action, so the same code runs inside the simulator, in its
own container, or behind a ROS 2 node.
"""
import math
import re
import numpy as np
from . import console, fieldmap as fm, nav, prompts, tools, verifier
from .context import TeamContext
from .llm import LLM, LLMUnavailable
from .messaging import SecureLink
from .safety import PAYLOAD_G, SafetyMonitor

CONDITION = re.compile(r"\b(if|once|when|until|till|unless|after|stop|return|back)\b", re.I)
SILENT_S, SEARCH_LIMIT_S, STUCK_S = 8.0, 150.0, 3.0
UNSAID_S = 20.0                     # a stuck teammate gets this long to say so itself
LATE_S = 30.0                       # an order older than this was missed, not just sent
CLOSE_M = 3.0                           # from here a working radio would be heard, even in a dead spot
DONE_CELLS = 6                      # a section is done when at most this many cells (6 m²) are left
RATE = 3.5                          # typical survey speed in m² per second, for planning figures


class Agent:
    def __init__(self, cfg, llm=None):
        fm.use(cfg.get("map", "field"))
        self.id, self.members = cfg["id"], cfg["members"]
        self.peers = [m for m in self.members if m not in (self.id, "operator")]
        self.boot = cfg.get("boot", 0)
        self.link = SecureLink(self.id, self.members, cfg.get("secret", "demo"), self.boot)
        self.llm = llm or LLM()
        self.schemas = tools.schemas()
        self.safety = SafetyMonitor()
        self.audit_every = cfg.get("camera_check_every_s", 60)
        self.t = 0.0
        self.pose, self.obs = [0.0, 0.0, 0.0], {}
        self.stuck, self.test, self.camera = False, None, "OK"
        self.team = TeamContext()                       # global context: this robot's copy of what the whole team must know
        self.roster = {}                                # each teammate's last status, and when this robot heard it
        self.frames, self.stale_from = [], None
        self.first_frame = np.full(fm.N_CELLS, -1)      # index of the image that first covered each cell
        self.unobservable = np.zeros(fm.N_CELLS, bool)
        self.order_done, self.order_t, self.order_new, self.recalled = True, 0.0, False, False  # recalled: went to the bay because the operator said so
        self.order_asked = self.narrow_asked = self.stop_asked = False  # doubtful missions are questioned once per order
        self.answered = False                           # told the operator something about the latest order
        self.memory, self.events, self.log = [], [], []
        self.action, self.arm_cmd, self.approvals = None, None, {}
        self.outbox, self.cmd, self.path = [], (0.0, 0.0), []
        self.images = {}                                # what teammates' images showed holding them
        self.said, self.waits, self.llm_error, self.failures = {}, 0, None, 0
        self._ping = -99.0
        self._hb = self._audit = self._stuck_t = 0.0
        self._shared, self._resend, self.changed = None, 0, False
        self._stuck_d, self._alone, self._told_done, self._near_seen = 0.0, False, False, None

    # ---- memory and events -------------------------------------------------
    def note(self, kind, text, **extra):
        self.log.append({"t": round(self.t, 1), "robot": self.id, "kind": kind, "text": text, **extra})
        if kind == "say":
            console.line(self.id, self.t, "SENDS", f"to {extra['to']}: {text}")
        elif kind in ("event", "result", "find"):
            console.line(self.id, self.t, {"event": "HEARS" if text.startswith(("Message", "Image", "Order")) else "NOTICES", "result": "RESULT", "find": "FINDS"}[kind], text)

    def remember(self, text):
        self.memory = (self.memory + [f"[{self.t:.0f} s] {text[:150]}"])[-6:]

    def event(self, text):
        self.events.append(text)
        self.note("event", text)

    # ---- team state --------------------------------------------------------
    @property
    def mission(self):
        return self.team.mission

    @property
    def debris(self):
        return self.team.finds

    @property
    def down(self):
        """Silent teammates that somebody found: what was seen, by whom and when."""
        return self.team.failed

    @property
    def row(self):
        """This robot's own row in the shared coverage."""
        return f"{self.id}:{self.boot}"

    @property
    def own(self):
        return self.first_frame >= 0

    def covered(self):
        return self.own | self.team.covered(but=self.row)

    def need(self, section=None):
        skip = self.unobservable | self.team.unobservable(but=self.row)
        n = fm.OBSERVABLE & ~self.covered() & ~skip
        if section:
            return n & (fm.CELL_SECTION == section)
        if self.mission:
            return n & np.isin(fm.CELL_SECTION, self.mission["sections"])
        return n & False

    def open_sections(self):
        return [s for s in (self.mission or {}).get("sections", []) if self.need(s).sum() > DONE_CELLS]

    def silent_for(self, rid):
        r = self.roster.get(rid)
        return self.t - r["heard"] if r else None

    def alive(self, rid):
        return rid in self.roster and self.silent_for(rid) < SILENT_S

    def dist(self, p):
        return math.hypot(p[0] - self.pose[0], p[1] - self.pose[1])

    def drive_dist(self, p):
        """How far this robot would have to drive. The LLM is told this one, so it is not misled by a mountain in between."""
        return nav.distance(self.pose, p)

    # ---- radio -------------------------------------------------------------
    def send(self, to, kind, text, data=None):
        self.outbox.append(self.link.seal({
            "to": to, "type": kind, "text": text, "t": round(self.t, 1),
            "position": [round(v, 1) for v in self.pose[:2]],
            "capabilities": self.capabilities(), "confidence": 0.9, "data": data or {}}))
        if kind in ("say", "image"):
            self.note("say", text, to=to)

    def capabilities(self):
        return {"camera": self.camera == "OK", "arm": True, "drive": not self.stuck,
                "navigate": self.can_navigate(), "arm_limit_g": PAYLOAD_G}

    def can_navigate(self):
        return self.camera == "OK" or not self.obs.get("nav_needs_camera")

    def heartbeat(self):
        a = self.action or {}
        frames = self.frames if self._resend else self.frames[-14:]
        self._resend = max(0, self._resend - 1)
        if console.PINGS and self.t - self._ping >= console.PINGS:
            self._ping = self.t
            console.line(self.id, self.t, "PING", f"at ({self.pose[0]:.0f}, {self.pose[1]:.0f}), {a.get('desc', 'idle')}, battery {self.obs['battery']:.0f}%, camera {self.camera}"
                         f"{', STUCK' if self.stuck else ''}. Last heard: " + (", ".join(f"{r} {self.silent_for(r):.0f} s ago" for r in self.roster) or "nobody yet"))
        self.team.set_coverage(self.row, self.t, self.own.copy(), self.unobservable.copy())
        self.send("team", "heartbeat", "", {                # local status first, then this robot's copy of the global context
            "pose": [round(v, 2) for v in self.pose], "battery": self.obs["battery"], "camera": self.camera,
            "stuck": self.stuck, "test": self.test, "doing": a.get("desc", "idle"), "section": a.get("section"),
            "since": a.get("since", 0), "recalled": self.recalled, "frames": frames, "team": self.team.share()})

    def receive(self, packets):
        for p in packets:
            m = self.link.open(p)
            if m and m["type"] in ("say", "image") and m["sender"] in self.roster:
                self.roster[m["sender"]]["spoke"] = self.t
            if m and m["to"] == "operator" and m["type"] == "say" and m["sender"] in self.roster:
                self.remember(f"{m['sender']} told the operator: {m['text']}")   # so that not everybody gives the same answer
                self.answered = True
            if not m or m["to"] not in (self.id, "team"):
                continue
            who, d = m["sender"], m["data"]
            if m["type"] == "heartbeat":
                if who == "operator":
                    self.roster_operator = self.t
                    for change in self.team.merge(d["team"], who):
                        self.react(*change)
                    continue
                old = self.roster.get(who)
                if d.get("recalled") and not (old or {}).get("recalled") and not self.recalled and self.conditional():
                    self.event(f"{who} is going back to the bay, because it judged that the operator's order asks for it. Check whether you should go too.")
                if old and self.t - old["heard"] > SILENT_S:
                    self.event(f"Radio contact with {who} is back. It is at ({d['pose'][0]:.0f}, {d['pose'][1]:.0f}), {d['doing']}.")
                if old is None and self.t > 15:
                    self.event(f"{who} has joined the team at ({d['pose'][0]:.0f}, {d['pose'][1]:.0f}).")
                self.roster[who] = {**{k: v for k, v in d.items() if k not in ("team", "frames")}, "heard": self.t, "warned": 0,
                                    "spoke": (old or {}).get("spoke", -99.0), "stuck_t": (old or {}).get("stuck_t") or self.t if d["stuck"] else None}
                if self.down.pop(who, None):
                    self.event(f"{who} was reported as failed, but it is answering again.")
                for change in self.team.merge(d["team"], who):
                    self.react(*change)
            elif m["type"] == "approval":
                self.approvals[d["request"]] = d["approved"]
            elif m["type"] == "order":
                if self.team.add_order(d["order"]):
                    self.react("order", d["order"])
            elif m["type"] in ("say", "image"):
                to = "you" if m["to"] == self.id else "the team"
                label = "Image" if m["type"] == "image" else "Message"
                if "mass_g" in d:
                    self.images[who] = d
                self.event(f'{label} from {who} to {to}: "{m["text"]}"')

    def learn_down(self, rid, seen):
        """A teammate found a silent robot. Believe it, unless the robot was heard after that."""
        r = self.roster.get(rid)
        if rid == self.id or rid in self.down or not r or r["heard"] > seen["t"]:
            return
        self.down[rid] = seen
        self.event(f"{seen['by']} found {rid}: {seen['text']} The operator has been told, and the search for {rid} is over. "
                   "Its unfinished section is free.")

    def report_down(self, rid, x, y, near, seconds):
        """Share what was seen with everyone. The state goes out with every heartbeat, so a lost message does no harm."""
        self.down[rid] = {"t": round(self.t, 1), "by": self.id, "x": round(x, 1), "y": round(y, 1),
                          "text": f"it is at ({x:.0f}, {y:.0f}), {fm.where(x, y)}. From {near:.1f} m away it did not move or answer the radio for {seconds:.0f} s, "
                                  "so it has probably failed or lost power."}
        self.send("operator", "say", f"I found {rid}: {self.down[rid]['text']} It needs recovery.")

    def later_order(self):
        """The operator's latest order, if it came after the mission was recorded. It stays in view until the next one."""
        return self.order if self.mission and self.order and self.order != self.mission["text"] else None

    def stop_condition(self):
        """What ends the mission early, as the robot that recorded the order understood it. The LLM judges when it is met."""
        return (self.mission or {}).get("stop") or ""

    def conditional(self):
        """True if an order beyond the plain survey stands, which may depend on what the team finds."""
        return bool(self.later_order() or self.stop_condition() or len(self.instructions()) > 1)

    def debris_text(self):
        return (f"{len(self.debris)} in total: " if self.debris else "") + ", ".join(f"{d['kind']} at ({d['x']:.0f}, {d['y']:.0f}){' blocking the road' if d['road'] else ''}" for d in self.debris) or "nothing yet"

    def add_debris(self, item):
        """Something this robot's own camera sees."""
        known = self.team.find(item)
        if known:
            known["views"] += 1
            return
        self.team.add_find(item, self.id)
        self.react("find", self.debris[-1])
        self.note("find", f"Found {item['kind']} (about {item['mass_g']:.0f} g) at ({item['x']:.0f}, {item['y']:.0f}), "
                          f"{fm.where(item['x'], item['y'])}{', blocking the road' if item['road'] else ''}. The team has found {len(self.debris)} in total")

    def react(self, kind, new):
        """The global context changed. Only changes that can alter this robot's next step ask the LLM for a new decision."""
        if kind == "order" and new["to"] in (self.id, "team"):
            age = self.t - new["t"]
            if new is self.my_orders()[-1]:
                self.waits, self.order_t, self.order_new, self.answered = 0, new["t"], age < LATE_S, age >= LATE_S
                self.order_done = bool(self.mission and self.mission["text"] == new["text"]) and age >= LATE_S
                self.order_asked = self.narrow_asked = self.stop_asked = False
            self.event(f'Order from the operator: "{new["text"]}"' if age < LATE_S else
                       f'You missed an order that the operator sent {age:.0f} s ago: "{new["text"]}"')
        elif kind == "mission":
            self._told_done = False
        elif kind == "find" and self.conditional() and not self.recalled:   # an order may depend on it, such as "if anyone finds debris"
            self.event(f"{'You' if new['by'] == self.id else new['by']} found debris: {new['kind']} at ({new['x']:.0f}, {new['y']:.0f}). "
                       f"The team has now found {len(self.debris)} in total.")
        elif kind == "failed":
            self.learn_down(*new)

    # ---- sensing -----------------------------------------------------------
    def sense(self, obs):
        self.t, self.obs, self.pose = obs["t"], obs, obs["pose"]
        f = obs["frame"]
        if f:
            last = self.frames[-1] if self.frames else None
            moved = last is None or math.hypot(f["x"] - last[2], f["y"] - last[3]) > 0.6 or abs(fm.wrap(f["th"] - last[4])) > 0.18
            if moved:
                self.frames.append([len(self.frames), round(self.t, 1), f["x"], f["y"], f["th"], f["hash"]])
                if self.camera == "OK":
                    idx = fm.credit_cells(f["x"], f["y"], f["th"])
                    new = idx[self.first_frame[idx] < 0]
                    self.first_frame[new] = len(self.frames) - 1
            if self.camera == "OK":
                for d in f["seen"]:
                    self.add_debris(d)
        self.watch_wheels(obs)
        self.watch_camera()
        self.watch_team()

    def watch_wheels(self, obs):
        blocked = any(self.dist((r["x"], r["y"])) < 1.3 for r in obs["robots_near"])
        if blocked:                                     # a robot in the way is not the same as being stuck
            self._stuck_t = self._stuck_d = 0.0
        elif abs(self.cmd[0]) > 0.25 and not self.stuck:
            self._stuck_t += obs["dt"]
            self._stuck_d += obs["moved"]
            if self._stuck_t >= STUCK_S:
                if self._stuck_d < 0.15:
                    self.stuck = True
                    self.stop_action("stopped: stuck")
                    self.event(f"ALERT: my wheels turn but I do not move. I am stuck at ({self.pose[0]:.0f}, {self.pose[1]:.0f}) in "
                               f"{fm.where(*self.pose[:2])}. I cannot free myself and do not know yet what is holding me.")
                self._stuck_t = self._stuck_d = 0.0
        near = obs.get("held_by")
        if not self.stuck:
            self._near_seen = None
        if self.stuck and self._near_seen and not near and self.camera == "OK":
            self.changed = True
            self.event("My camera shows the object that was against my wheels has been moved away. I have not tested whether I can move.")
        self._near_seen = near

    def watch_camera(self):
        if self.t - self._audit < self.audit_every or self.camera == "FAILED":
            return
        self._audit = self.t
        stale = verifier.fresh_frames(self.frames)[1]
        if len(stale) >= 5:
            self.camera = "SUSPECT"
            self.event(f"ALERT: camera self-check. My last {len(stale)} images are identical although I kept moving. "
                       "Coverage I reported since then may be wrong.")

    def watch_team(self):
        quiet = [r for r in self.roster if self.silent_for(r) > 3.5]
        alone = bool(self.roster) and len(quiet) == len(self.roster) and self.t - getattr(self, "roster_operator", self.t) > 3.5
        if alone and not self._alone:
            self.event(f"ALERT: I hear neither teammates nor the operator. I may be in a radio dead spot. I am {fm.where(*self.pose[:2])}. "
                       "They cannot hear me either and may come to look for me here.")
        elif self._alone and not alone:
            self.event("Radio contact is back.")
            self._resend = 4                        # teammates and the operator missed the images taken meanwhile
            for r in self.roster.values():
                r["heard"] = self.t
        self._alone = alone
        for rid, r in self.roster.items():
            s = self.silent_for(rid)
            stage = 0 if s < SILENT_S or alone else 1 if s < SEARCH_LIMIT_S else 2
            if stage > r["warned"] and rid not in self.down:
                r["warned"] = stage
                x, y = r["pose"][:2]
                if stage == 1:
                    head = ["east", "north", "west", "south"][round(r["pose"][2] / (math.pi / 2)) % 4]
                    self.event(f"ALERT: {rid} has been silent for {s:.0f} s. Last known position ({x:.0f}, {y:.0f}), {fm.where(x, y)}, "
                               f"heading {head}, {r['doing']}. Distance from you {self.drive_dist((x, y)):.0f} m. It may have failed or lost its signal.")
                else:
                    self.event(f"ALERT: the {SEARCH_LIMIT_S:.0f} s search limit for {rid} has passed. Last known position ({x:.0f}, {y:.0f}).")
            if r.get("stuck_t") and s < SILENT_S and self.t - r["stuck_t"] > UNSAID_S and r["spoke"] < r["stuck_t"]:
                r["spoke"] = self.t                     # its status says it is stuck, but no message from it arrived
                self.event(f"{rid} is stuck at ({r['pose'][0]:.0f}, {r['pose'][1]:.0f}) and has not said anything about it.")
        a = self.action
        if a and a.get("section"):
            for rid, r in self.roster.items():
                if self.alive(rid) and r["section"] == a["section"] and (r["since"], rid) < (a["since"], self.id):
                    self.stop_action("stopped")
                    self.event(f"{rid} was already surveying Section {r['section']}, so I stopped. Choose other work.")
                    return
        if self.mission and not self._told_done and not self.open_sections():
            self._told_done = True
            self.event("All mission sections are now covered.")
        elif self._told_done and self.open_sections():
            self._told_done = False
            self.event("Coverage was withdrawn, so mission work is open again: Section " + ", ".join(map(str, self.open_sections())) + ".")

    # ---- the LLM's view ----------------------------------------------------
    def situation(self):
        """Everything the LLM needs, kept short: on a computer without a graphics card, every word costs time."""
        p, a, out = self.pose, self.action, ["TEAM (global context, shared by all robots):"]
        later = self.later_order()
        if later:
            out.append(f'OPERATOR\'S LATEST ORDER, {self.t - self.order_t:.0f} s ago. Where it differs from the mission or an earlier order, it wins: "{later}"')
        if self.stop_condition() and not later:         # a later order may have changed it
            out.append(f'The mission ends early on this condition: "{self.stop_condition()}"')
        if self.conditional() or self.debris:
            out.append(f"Debris (obstacles) the team has found: {self.debris_text()}.")
        if self.conditional():
            if self.recalled:
                out.append("You are returning or have returned to the bay for the operator's order. Stay there and wait, unless a new order gives you work.")
        if self.mission:
            out.append(f'Mission: "{self.mission["text"]}"')
            free, done = self.free_sections(), []
            for s in self.mission["sections"]:
                if self.need(s).sum() <= DONE_CELLS:
                    done.append(str(s))
                    continue
                who = [f"{r} is on it" if self.alive(r) else f"{r} was on it but is silent" for r in self.roster
                       if self.roster[r]["section"] == s and r not in self.down]
                if a and a.get("section") == s:
                    who.append("you are on it")
                out.append(f"Section {s}: {'FREE, ' if s in free and not who else ''}{self.need(s).sum() * fm.CELL_AREA:.0f} m² left, "
                           f"{self.drive_dist(((s - .5) * fm.SECTION_W, 15)):.0f} m away{', ' + ', '.join(who) if who else ''}")
            if done:
                out.append("Covered: Section " + ", ".join(done))
            if len(done) == len(self.mission["sections"]) and not self.debris:    # for the final report
                out.append(f"Debris the team has found: {self.debris_text()}.")
            if self.camera == "FAILED":
                out.append("You CANNOT SURVEY any section, because your camera failed. Your teammates cover the rest."
                           + ("" if self.cannot_drive() else " Use return_to_bay, unless somebody needs you."))
            elif not a and not free:
                out.append("No section is free. Use return_to_bay if nobody needs you.")
        elif self.order and not self.order_done:
            out.append(f'Open order, not recorded as a mission: "{self.order}"')
        else:
            out.append("No mission.")
        held = self.obs.get("held_by")
        drive = "STUCK until movement_test passes" if self.stuck else "OK"
        if not self.can_navigate():
            drive += ", but you CANNOT NAVIGATE without a camera; you can follow a teammate"
        cam = "FAILED, not repairable here" if self.camera == "FAILED" else self.camera
        out.append("YOU (local context):")
        out.append(f"You are {self.id} at ({p[0]:.0f}, {p[1]:.0f}), {fm.where(p[0], p[1])}. Time {self.t:.0f} s. Camera {cam}. Drive {drive}. "
                   f"Doing now: {a['desc'] if a else 'nothing'}.")
        if held and self.camera == "OK":
            out.append(f"Your camera shows what holds YOU: {held['look']}, about {held['mass_g']:.0f} g. Your own arm cannot reach it. "
                       "Teammates see it only if you use share_image.")
        if self.roster:
            out.append("TEAMMATES, as you last heard them:")
        for rid in self.peers:
            r = self.roster.get(rid)
            if not r:
                continue
            x, y = r["pose"][:2]
            flags = ["STUCK"] if r["stuck"] else []
            if r["camera"] != "OK":
                flags.append("camera FAILED for good, so it cannot survey" if r["camera"] == "FAILED" else "camera suspect")
            s = self.silent_for(rid)
            if rid in self.down:
                out.append(f"{rid}: FOUND, NOT WORKING. {self.down[rid]['by']} saw it: {self.down[rid]['text']} The operator knows. Do not search for it again.")
                continue
            if s > SILENT_S:
                flags.append(f"SILENT for {s:.0f} s")
            out.append(f"{rid}: ({x:.0f}, {y:.0f}), {self.drive_dist((x, y)):.0f} m from you, {r['doing']}{', ' + ', '.join(flags) if flags else ''}.")
            if r["stuck"] and s <= SILENT_S and not self.stuck:
                out.append("  " + self.help_figures(rid))
        if not a and self.mission and not later and not self.recalled and self.free_sections() and self.camera == "OK" and not self.stuck:
            out.append(f"You are idle, and these sections are free for you to survey now: {', '.join(map(str, self.free_sections()))}.")
        if self.memory:
            out.append("Recent:\n" + "\n".join(self.memory))
        return "\n".join(out)

    def help_figures(self, rid):
        """Arithmetic for the help decision. It informs the LLM; it does not decide."""
        x, y = self.roster[rid]["pose"][:2]
        able = 1 + sum(self.alive(r) and self.roster[r]["camera"] == "OK" and not self.roster[r]["stuck"] for r in self.peers)
        t_help, t_not = help_times(self.need().sum() * fm.CELL_AREA, self.drive_dist((x, y)), able)
        others = [(nav.distance(q["pose"], (x, y)), r) for r, q in self.roster.items()
                  if r != rid and self.alive(r) and not q["stuck"]]
        near = min(others + [(self.drive_dist((x, y)), "you")])
        helper = next((r for r, q in self.roster.items() if self.alive(r) and q["doing"] == f"helping {rid}"), None)
        img = self.images.get(rid)
        if not img:
            object_ = f"You have NO image of what holds {rid}, so its weight is unknown."
        else:
            fits = "within" if img["mass_g"] <= PAYLOAD_G else "FAR ABOVE"
            object_ = f"The image shows {img['look']}, about {img['mass_g']:.0f} g, {fits} the {PAYLOAD_G} g arm limit."
        if img and img["mass_g"] > PAYLOAD_G:
            return object_ + f" No robot can move it, so nobody can free {rid}. Only the operator can recover it."
        return (f"{object_} {helper + ' is ALREADY HELPING ' + rid + '. ' if helper else ''}The nearest able robot is {near[1]} ({near[0]:.0f} m). "
                f"If you free {rid}, the survey ends in about {t_help:.0f} s. If nobody can, about {t_not:.0f} s.")

    def my_orders(self):
        """Orders to the team or to this robot, oldest first."""
        return [o for o in self.team.orders if o["to"] in (self.id, "team")]

    @property
    def order(self):
        mine = self.my_orders()
        return mine[-1]["text"] if mine else None

    def instructions(self):
        """The operator's orders still in force, oldest first. The LLM works out what a later one changes. A new survey starts afresh."""
        said = [o["text"] for o in self.my_orders() if not self.mission or o["n"] >= self.mission.get("since", 0)]
        said = [o for n, o in enumerate(said) if o not in said[n + 1:]]
        if self.mission and self.mission["text"] not in said:
            said = [self.mission["text"]] + said        # it was ordered to a teammate
        return said if len(said) <= 8 else [o for o in said[:-7] if self.mission and o == self.mission["text"]] + said[-7:]

    def prompt(self, news):
        """What the LLM reads for one decision. The last lines weigh most with small models."""
        text = self.situation() + "\n\nNEW:\n" + "\n".join("- " + n for n in news)
        if self.order and not self.mission and not self.order_done:
            text += "\n\nIf the open order is to survey or search, first record it for the team with accept_mission."
        elif self.conditional() and (self.order_new or not self.recalled):
            text += "\n\nThe operator's instructions, oldest first:\n" + "\n".join(f'{n}. "{o}"' for n, o in enumerate(self.instructions(), 1)) + (" (newest)" if len(self.instructions()) > 1 else "")
            text += (f"\nDebris (obstacles) the whole team has found: {self.debris_text()}.\n"
                     + ("Where two instructions differ, such as in a number, use only the newer one and forget the older number. "
                        "What the newer one does not mention stays in force. A question changes nothing.\n" if len(self.instructions()) > 1 else ""))
            if self.later_order() and self.answered:
                text += "The operator has been sent a message since the last one, so if it was only a question and Recent shows the answer, it is done. "
            elif self.later_order() and self.order_new:
                text += "If the last one is a question, answer it now with send_message to operator. "
            text += ("Decide what they ask of you now. If a condition is met, do what it asks, such as return_to_bay. "
                     "If it is not met yet, go on with your work.")
        return text + "\n\nCall one tool."

    def think(self):
        news, self.events = self.events, []
        if self.mission and self.mission["text"] == self.order:
            news = [n.replace("Order from the operator:", "Order from the operator, already recorded as the team mission. Choose your section:") for n in news]
        console.line(self.id, self.t, "THINKS", f"about: {' | '.join(news)}")
        prompt, later = self.prompt(news), self.later_order()
        msgs = [{"role": "system", "content": prompts.system()}, {"role": "user", "content": prompt}]
        for attempt in range(6):
            try:
                live = console.Stream(self.id, self.t)
                msg, calls, stats = self.llm.chat(msgs, self.schemas, seed=int(self.t * 10) + attempt, **({"on_text": live.add} if console.ON else {}))
                live.flush()
            except LLMUnavailable as e:
                self.events, self.llm_error = news + self.events, str(e)
                if str(e) != "cancelled":                # ending a run is not an error
                    console.line(self.id, self.t, "LLM ERROR", e)
                return
            self.llm_error = None
            console.line(self.id, self.t, "LLM TIME", f"{stats['seconds']:.1f} s with {getattr(self.llm, 'model', 'test model')}: {stats.get('timing', '')}")
            msgs.append(msg)
            if not calls:
                msgs.append({"role": "user", "content": prompts.NO_TOOL})
                self.note("refused", "The model answered without calling a tool.", seconds=stats["seconds"])
                continue
            name, args = calls[0]
            if "tool_calls" in msg:
                msg["tool_calls"] = msg["tool_calls"][:1]
            ok, text = self.call(name, args)
            reason = str(args.pop("reason", ""))[:400]
            shown = f"{name}({', '.join(f'{k}={v}' for k, v in args.items() if k != 'text')})"
            console.line(self.id, self.t, "DECIDES", f"{shown}  because: {reason}")
            if not ok:
                console.line(self.id, self.t, "REFUSED", text)
            self.note("tool" if ok else "refused", shown if ok else f"{shown}: {text}", reason=reason, tool=name,
                      args=args, seconds=stats["seconds"], prompt=prompt if attempt == 0 else None)
            if ok and name == "send_message" and later and self.order_new:
                self.order_new = False                  # talking about an order does not carry it out
                self.answered = str(args.get("to")).strip().lower() == "operator"
                self.remember(f"You called {shown}.")
                text = ("sent. If the operator only asked a question, go on with your work: continue_current, or wait if you have none. "
                        "If it was an order, talking does not carry it out, so now call the tool that does")
            elif ok and (tools.KIND[name] == "act" or name == "accept_mission" and self.action):
                self.order_new = False
                if attempt == 0 or name != "continue_current":
                    for n in news:
                        self.remember(n)
                if name != "continue_current":
                    self.remember(f"You called {shown}" + (f': "{args["text"]}"' if "text" in args else "") + ".")
                return
            if ok and name != "send_message":
                self.remember(f"{shown}: {text}")
            msgs.append(self.llm.tool_reply(msg, name, text if ok else f"REFUSED: {text}. Choose a different step."))
        self.failures += 1
        for n in news:
            self.remember(n)
        self.note("refused", "No valid decision after 6 tries. Holding for 10 s.")
        if not self.action:
            self.start("holding", self.do_wait(10))

    # ---- tools -------------------------------------------------------------
    def call(self, name, args):
        if name not in tools.KIND:
            return False, f"there is no tool called {name}"
        try:
            kw = {k: args[k] for k in tools.PARAMS[name] if k in args or k != "stop_condition"}
            return getattr(self, "tool_" + name)(**kw)
        except KeyError as e:
            return False, f"{name} needs {e}"
        except (TypeError, ValueError) as e:
            return False, f"bad arguments: {e}"

    def start(self, desc, gen, **extra):
        if self.action:
            self.stop_action("stopped to do something else")
        self.action = {"desc": desc, "gen": gen, "since": round(self.t, 1), **extra}

    def stop_action(self, why):
        if self.action:
            self.note("result", f"{self.action['desc']}: {why}")
            self.action = None
        self.path, self.cmd, self.arm_cmd = [], (0.0, 0.0), None

    def cannot_drive(self):
        if self.stuck:
            return "you are stuck. Ask for help, or use movement_test after something changed"
        if not self.can_navigate():
            return "you cannot navigate without a camera. Ask a teammate to lead you, then follow it"
        return None

    def mate(self, robot):
        rid = str(robot).strip().lower().replace("-", "_").replace(" ", "_")
        rid = rid if rid.startswith("ugv_") else "ugv_" + rid
        if rid == self.id:
            raise ValueError("that is you, name a teammate")
        if rid not in self.roster:
            raise ValueError(f"no teammate called {robot}. Teammates: {', '.join(self.roster)}")
        return rid

    def tool_accept_mission(self, sections, my_section, stop_condition=""):
        secs = sorted({int(s) for s in (sections if isinstance(sections, list) else [sections])})
        if not secs or any(s not in fm.SECTIONS for s in secs):
            return False, "sections must be numbers from 1 to 6"
        if not self.order:
            return False, "the operator has not ordered a survey"
        same = self.mission and self.mission["text"] == self.order
        stop = str(stop_condition or "").strip()
        stop = "" if stop.lower().strip(".") in ("none", "no", "n/a", "null", "empty", "empty text", "not specified") else stop[:200]
        if not stop and not (same and self.stop_condition()) and CONDITION.search(self.order) and not self.stop_asked:
            self.stop_asked = True
            return False, ("the order may say when to stop or go back. If it does, repeat accept_mission with those words as stop_condition. "
                           "If it does not, repeat it as it was")
        if not same and len(secs) < len(fm.SECTIONS) and not any(c.isdigit() for c in self.order) and not self.narrow_asked:
            self.narrow_asked = True
            return False, ("sections is what the WHOLE TEAM must cover, and the order names no section numbers. "
                           "Give all six, unless the order clearly means only a part of the field")
        if same:
            secs = self.mission["sections"]             # a teammate already recorded this order for everyone
            stop = self.stop_condition() or stop
        elif self.mission and self.open_sections() and self.pose[0] > 0 and not self.order_asked:
            self.order_asked = True
            return False, ("this would replace the mission that is still running. If the order calls robots back, use return_to_bay. "
                           "If its condition is not met yet, use continue_current. Repeat accept_mission only if the order is for a new survey")
        if not (same and self.mission["sections"] == secs and self.stop_condition() == stop):
            since = self.mission.get("since", 0) if same else self.my_orders()[-1]["n"] if self.mission else 0  # orders before the first survey order still count
            self.team.set_mission({"sections": secs, "text": self.order, "stop": stop, "since": since, "stamp": [round(self.t, 1), self.id]})
            self._told_done = False
        self.order_done = True
        ok, why = self.tool_survey_section(my_section)
        return True, "recorded, and started your section" if ok else f"Mission recorded, but you did not start: {why}. Choose your own work"

    def free_sections(self):
        """Open sections that nobody is on. None for a robot whose own camera failed, because it cannot survey."""
        if self.camera == "FAILED":
            return []
        busy = {r["section"] for rid, r in self.roster.items() if self.alive(rid)}
        return [s for s in self.open_sections() if s not in busy]

    def tool_survey_section(self, section):
        s = int(section)
        if s not in fm.SECTIONS:
            return False, "sections are numbered 1 to 6"
        if self.cannot_drive():
            return False, self.cannot_drive()
        if self.camera != "OK":
            return False, f"your camera is {self.camera}, so you cannot survey any section. " + (
                "Use check_camera" if self.camera == "SUSPECT" else "Use return_to_bay, or follow a teammate that leads you")
        if self.order and not self.order_done and not self.mission:
            return False, "first record the operator's order with accept_mission, with every section the whole team must cover"
        if self.action and self.action.get("section") == s:
            return True, "already on it"
        for rid, r in self.roster.items():
            if self.alive(rid) and r["section"] == s:
                return False, f"{rid} is already surveying Section {s}. Free sections: {', '.join(map(str, self.free_sections())) or 'none'}"
        if self.need(s).sum() <= DONE_CELLS:
            return False, f"Section {s} is already covered. Free sections: {', '.join(map(str, self.free_sections())) or 'none'}"
        self.recalled = False
        self.start(f"surveying Section {s}", self.do_survey(s), section=s)
        return True, "started"

    def tool_continue_current(self):
        if not self.action:
            return False, "you are not doing anything. Choose a task" + (
                f". Free sections: {', '.join(map(str, self.free_sections()))}" if self.free_sections() and not self.cannot_drive()
                else ", such as return_to_bay" if not self.cannot_drive() else ", such as wait")
        return True, "continuing"

    def say(self, to, kind, text, data=None):
        to = str(to).strip().lower()
        to = to if to in ("team", "operator") else self.mate(to)
        key = (to, text.strip().lower()[:60])
        if self.t - self.said.get(key, -99) < 40:
            return False, "you already sent that. Use wait, or do something else"
        self.said[key] = self.t
        self.send(to, kind, text, data)
        if to == "operator" and not self.mission:
            self.order_done = True
        if not self.action and not (to == "operator" and self.order_done and not self.open_sections() and not self.stuck):
            self.start("waiting for a reply", self.do_wait(15))
        return True, "sent"

    def tool_send_message(self, to, text):
        if not str(text).strip():
            return False, "the text is empty"
        return self.say(to, "say", str(text)[:500])

    def tool_request_image(self, robot):
        rid = self.mate(robot)
        if self.stuck:
            return False, "you are the stuck one. Use share_image to show the team what is holding you"
        if not self.alive(rid):
            return False, f"{rid} is silent and cannot hear you. Someone has to go and look"
        if not self.roster[rid]["stuck"]:
            return False, f"{rid} is not stuck"
        if rid in self.images:
            return False, f"you already have it: {self.images[rid]['look']}, about {self.images[rid]['mass_g']:.0f} g"
        return self.say(rid, "say", "Please use share_image to show me what is holding you, so I can judge whether my arm can move it.")

    def tool_share_image(self, to):
        if self.camera != "OK":
            return False, f"your camera is {self.camera}"
        h, data = self.obs.get("held_by"), None
        if h:
            data = h
            text = f"Camera image from {self.id} at ({self.pose[0]:.0f}, {self.pose[1]:.0f}): {h['look']}, estimated weight {h['mass_g']:.0f} g."
        else:
            text = f"Camera image from {self.id} at ({self.pose[0]:.0f}, {self.pose[1]:.0f}): {self.describe()}"
        return self.say(to, "image", text, data)

    def tool_clear_obstruction(self, robot):
        rid = self.mate(robot)
        if self.cannot_drive():
            return False, self.cannot_drive()
        if self.action and self.action["desc"] == f"helping {rid}":
            return True, "already on it"
        if not self.roster[rid]["stuck"]:
            return False, f"{rid} is not stuck, so there is nothing to clear"
        img = self.images.get(rid)
        if img and self.safety.check_arm(img["mass_g"], False, False):
            return False, f"the image shows {img['look']}, and {self.safety.check_arm(img['mass_g'], False, False)}"
        for o, r in self.roster.items():
            if o != rid and self.alive(o) and r["doing"] == f"helping {rid}":
                return False, f"{o} is already helping {rid}"
        self.start(f"helping {rid}", self.do_clear(rid))
        return True, "started"

    def tool_movement_test(self):
        if not self.stuck:
            return False, "you are not stuck. A stuck teammate has to run its own test"
        if self.action and self.action["desc"].startswith("testing"):
            return True, "already on it"
        if self.test and not self.changed and self.t - self.test["t"] < 90:
            return False, "nothing has changed since your last test failed. Ask the team for help, share an image, or wait"
        self.changed = False
        self.start("testing whether I can move", self.do_movement_test())
        return True, "started"

    def tool_check_camera(self):
        good, stale = verifier.fresh_frames(self.frames)
        if not stale or len(stale) < 5:
            return True, "The camera is working: recent images all differ"
        self.camera, self.stale_from = "FAILED", stale[0][0]
        if self.action and self.action.get("section"):  # give up the claim, or teammates could not take over
            self.stop_action("stopped: the camera failed")
        g, bad = good[-1], self.first_frame >= self.stale_from
        parts = [f"Section {s}: {n * fm.CELL_AREA:.0f} m²" for s in fm.SECTIONS if (n := int((bad & (fm.CELL_SECTION == s)).sum()))]
        return True, (f"The camera froze. The last good image was at {g[1]:.0f} s, at ({g[2]:.0f}, {g[3]:.0f}), {fm.where(g[2], g[3])}. "
                      f"Coverage claimed after that has no image behind it: {', '.join(parts) or 'none'}")

    def tool_withdraw_coverage(self):
        if self.stale_from is None:
            return False, ("your camera has not failed, so there is no coverage to withdraw. To drive back, use return_to_bay" if self.camera == "OK"
                           else "use check_camera first to find what is unsupported")
        bad = self.first_frame >= self.stale_from
        if not bad.any():
            return False, "nothing is left to withdraw"
        self.first_frame[bad] = -1
        secs = sorted({int(s) for s in fm.CELL_SECTION[bad]})
        return True, (f"Withdrew {bad.sum() * fm.CELL_AREA:.0f} m² in Section {', '.join(map(str, secs))}. Coverage before the freeze is kept. "
                      "Teammates can now survey the gap. Tell them, then decide what you can still do")

    def go(self, x, y, desc, gen):
        why = self.cannot_drive() or self.safety.check_goal(x, y)
        if why:
            return False, why
        self.recalled = False
        self.start(desc, gen)
        return True, "started"

    def tool_go_look(self, x, y):
        x, y = float(x), float(y)
        return self.go(x, y, f"going to look at ({x:.0f}, {y:.0f})", self.do_look(x, y))

    def tool_drive_to(self, x, y):
        x, y = float(x), float(y)
        return self.go(x, y, f"driving to ({x:.0f}, {y:.0f})", self.do_drive(x, y))

    def tool_drive_relative(self, forward_m, left_m):
        f, l, (px, py, th) = float(forward_m), float(left_m), self.pose
        x, y = px + f * math.cos(th) - l * math.sin(th), py + f * math.sin(th) + l * math.cos(th)
        return self.go(x, y, f"driving {f:.0f} m forward and {l:.0f} m left", self.do_drive(x, y))

    def tool_return_to_bay(self):
        later = bool(self.later_order() or (self.conditional() and self.free_sections()))
        if self.mission and not later and self.camera == "OK" and not self.stuck and self.free_sections():
            return False, f"mission work is still free: Section {', '.join(map(str, self.free_sections()))}"
        k = self.members.index(self.id)
        if self.dist((fm.BAY[0], fm.BAY[1] + 3 * (k - 1))) < 1.5:
            self.recalled = self.recalled or later
            return False, "you are already at the bay. Use wait"
        ok, why = self.go(fm.BAY[0], fm.BAY[1] + 3 * (k - 1), "returning to the bay", self.do_drive(fm.BAY[0], fm.BAY[1] + 3 * (k - 1), bay=True))
        self.recalled = ok and later
        return ok, why

    def tool_follow(self, robot):
        rid = self.mate(robot)
        if self.stuck:
            return False, self.cannot_drive()
        self.start(f"following {rid}", self.do_follow(rid))
        return True, "started"

    def tool_lead_to_bay(self, robot):
        rid = self.mate(robot)
        if self.cannot_drive():
            return False, self.cannot_drive()
        if self.roster[rid]["stuck"]:
            return False, f"{rid} is stuck and cannot follow"
        if self.roster[rid]["pose"][0] < 0:
            return False, f"{rid} is already at the bay"
        for o, r in self.roster.items():
            if self.alive(o) and r["doing"] == f"leading {rid} to the bay":
                return False, f"{o} is already leading {rid}"
        self.start(f"leading {rid} to the bay", self.do_lead(rid))
        return True, "started"

    def tool_wait(self, seconds):
        self.waits += 1
        s = min(180, max(float(seconds), 10 * 2 ** min(self.waits - 1, 4)))
        self.start(f"waiting {s:.0f} s", self.do_wait(s))
        return True, "waiting"

    # ---- carrying out actions (each yields once per tick, and returns a result) ----
    def do_wait(self, seconds):
        end = self.t + seconds
        coming = (f"helping {self.id}", f"leading {self.id} to the bay")
        # Do not wake the LLM just because time passed while a teammate is on its way.
        while self.t < end or any(self.alive(o) and r["doing"] in coming for o, r in self.roster.items()):
            yield
        if self.recalled and self.pose[0] < 0:
            return None                                 # back at the bay as ordered: wait for the operator's next order
        if not self.open_sections() and self.order_done and not self.stuck:
            if self.pose[0] < 0 or not self.mission:
                return None                             # parked, with nothing left to do: stop asking the LLM
            return "Finished waiting. The survey is covered, and you are not at the bay"
        return "Finished waiting"

    def discs(self, skip=None):
        out = [(d["x"], d["y"], 0.75) for d in self.debris]
        near = {r["id"]: (r["x"], r["y"]) for r in self.obs["robots_near"]}
        for rid, r in self.roster.items():
            if rid != skip:
                out.append((*near.get(rid, tuple(r["pose"][:2])), 1.35))
        return out

    def travel(self, x, y, heading=None, tol=0.35, speed=1.0, skip=None, until=None):
        """Drive to a point around obstacles. Returns True on arrival, False if there is no way."""
        start_d, last_gain, best, plan_t, way = self.dist((x, y)), self.t, 1e9, -9.0, []
        while True:
            if until and until():
                self.cmd = (0.0, 0.0)
                return True
            if self.t - plan_t > 2 or not way:
                way, plan_t = nav.plan(self.pose, (x, y), self.discs(skip)), self.t
                if not way:
                    self.cmd = (0.0, 0.0)
                    if self.t - last_gain > 12:
                        return False
                    yield
                    continue
            while len(way) > 1 and self.dist(way[0]) < 0.5:
                way.pop(0)
            self.path = [[round(a, 1), round(b, 1)] for a, b in way]
            d = nav.length(self.pose, way) if fm.MOUNTAINS else self.dist(way[-1])     # the way round a mountain first leads away from the goal
            if d < best - 0.2:
                best, last_gain = d, self.t
            if self.t - last_gain > 30:
                return False
            if len(way) == 1 and d < tol:
                break
            others = [(r["x"], r["y"]) for r in self.obs["robots_near"] if r["id"] != skip]
            err = fm.wrap(nav.give_way(self.pose, way[0], others) - self.pose[2])
            v = 0.0 if abs(err) > 0.6 else speed * math.cos(err) * min(1.0, 0.35 + self.dist(way[0]))
            self.cmd = (v, max(-1.4, min(1.4, 2.2 * err)))
            yield
        self.path = []
        while heading is not None and abs(fm.wrap(heading - self.pose[2])) > 0.06:
            self.cmd = (0.0, max(-1.4, min(1.4, 2.5 * fm.wrap(heading - self.pose[2]))))
            yield
        self.cmd = (0.0, 0.0)
        return self.dist((x, y)) < max(2.5, tol + 0.3)

    def do_drive(self, x, y, bay=False):
        ok = yield from self.travel(x, y)
        at = f"({self.pose[0]:.0f}, {self.pose[1]:.0f}), {fm.where(*self.pose[:2])}"
        if bay and ok and not self.open_sections():
            self.remember("You are parked at the bay.")
            return None
        return f"Arrived at {at}" if ok else f"The way is blocked. Stopped at {at}"

    def do_survey(self, s):
        x0 = (s - 1) * fm.SECTION_W
        for x, y in nav.lanes(s, self.need(s), self.pose):
            yield from self.travel(x, y, until=lambda: self.need(s)[np.abs(fm.CX - x) < nav.BAND].sum() == 0)
        tries = {}
        while True:
            idx = np.nonzero(self.need(s))[0]
            if len(idx) <= 2:
                break
            view, cell = nav.viewpoint(idx, self.pose, nav.blocked_grid(self.discs()))
            if view:
                yield from self.travel(*view[:2], heading=view[2], until=lambda: not self.need(s)[cell])
                yield
                yield
            tries[cell] = tries.get(cell, 0) + 1
            if self.need(s)[cell] and (not view or tries[cell] >= 2):
                self.unobservable[cell] = True
        if self.unobservable[fm.CELL_SECTION == s].any():
            n = int(self.unobservable[fm.CELL_SECTION == s].sum())
            self.note("result", f"{n} m² of Section {s} could not be seen from any clear spot and is left uncovered")
        found = [f"{d['kind']} at ({d['x']:.0f}, {d['y']:.0f}){' blocking the road' if d['road'] else ''}"
                 for d in self.debris if x0 <= d["x"] < x0 + fm.SECTION_W]
        return f"Finished surveying Section {s}. Found: {', '.join(found) or 'nothing'}"

    def describe(self):
        seen = [f"{d['kind']} at ({d['x']:.0f}, {d['y']:.0f}), about {d['mass_g']:.0f} g" for d in self.obs["frame"]["seen"]]
        near = [f"{s['name']} at ({p[0]:.0f}, {p[1]:.0f})" for s in fm.STRUCTURES if s["name"] in fm.PLACES
                and self.dist(p := fm.PLACES[s["name"]]) < 12]
        bots = [f"{r['id']} at ({r['x']:.0f}, {r['y']:.0f})" for r in self.obs["robots_near"]]
        return "; ".join(seen + near + bots) or "open ground, nothing notable"

    def do_look(self, x, y):
        close = lambda: [r["id"] for r in self.obs["robots_near"] if self.dist((r["x"], r["y"])) < CLOSE_M]
        known = set(close()) | set(self.down)           # stop early only for a silent robot that is new, not for one already here
        sought = lambda: [r for r in close() if r not in known and r in self.roster and not self.alive(r)]
        contacts = {r for r in self.roster if self.silent_for(r) > SILENT_S}
        ok = yield from self.travel(x, y, tol=1.2, until=sought)
        found, bots, turned, last = [], {}, 0.0, self.pose[2]
        first, began = {}, self.t
        while turned < 2 * math.pi:
            self.cmd = (0.0, 1.2)
            yield
            turned, last = turned + abs(fm.wrap(self.pose[2] - last)), self.pose[2]
            if self.camera == "OK":
                for d in self.obs["frame"]["seen"]:
                    if not any(f["kind"] == d["kind"] and math.hypot(f["x"] - d["x"], f["y"] - d["y"]) < 1.5 for f in found):
                        found.append(d)
            for r in self.obs["robots_near"]:
                bots[r["id"]] = r
                first.setdefault(r["id"], r)
        self.cmd = (0.0, 0.0)
        for _ in range(8):
            yield
        parts = []
        for rid, r in bots.items():
            near = self.dist((r["x"], r["y"]))
            if self.alive(rid):
                say = "in radio contact"
            elif rid in self.down:
                say = "still not working, as already reported"
            elif math.hypot(r["x"] - first[rid]["x"], r["y"] - first[rid]["y"]) > 0.3:
                say = "in sight and MOVING but not heard, so its radio is probably out. Go within 2 m of it to get the link back"
            elif near > CLOSE_M + 0.5:
                say = f"in sight, but {near:.0f} m is too far to tell whether its radio works. Go within 2 m of it"
            else:
                self.report_down(rid, r["x"], r["y"], near, self.t - began)
                say = (f"NOT answering the radio at close range and not moving for {self.t - began:.0f} s, so it has probably failed. "
                       "You told the operator and the team. The search is over, so choose other work")
            parts.append(f"{rid} at ({r['x']:.0f}, {r['y']:.0f}), {say}")
        parts += [f"{d['kind']} at ({d['x']:.0f}, {d['y']:.0f}), about {d['mass_g']:.0f} g" for d in found]
        parts += [f"the {n}" for n, p in fm.PLACES.items() if n != "bay" and self.dist(p) < 12]
        missing = [r for r in contacts if r not in bots and not self.alive(r)]
        if missing:
            parts.append(f"{', '.join(missing)} is NOT visible from here")
        at = f"({self.pose[0]:.0f}, {self.pose[1]:.0f}), {fm.where(*self.pose[:2])}"
        return f"{'Looked around' if ok else 'The way was blocked; looked around'} at {at}. Seen: {'; '.join(parts) or 'open ground, nothing notable'}"

    def do_clear(self, rid):
        x, y = self.roster[rid]["pose"][:2]
        a = math.atan2(self.pose[1] - y, self.pose[0] - x)
        ok = yield from self.travel(x + 1.25 * math.cos(a), y + 1.25 * math.sin(a), skip=rid,
                                    until=lambda: self.dist((x, y)) < 1.35 or not self.roster[rid]["stuck"])
        if not self.roster[rid]["stuck"]:
            return f"{rid} is no longer stuck, so nothing to clear"
        if not ok or self.dist((x, y)) > 1.7:
            return f"Could not get next to {rid}"
        for _ in range(5):
            self.cmd = (0.0, 0.0)
            yield
        c = self.obs.get("close_look")
        if not c or c["robot"] != rid:
            return f"Looked at {rid} up close and saw no object against its wheels"
        why = self.safety.check_arm(c["mass_g"], False, False)
        if why:
            return f"Up close, {rid} is held by {c['look']}. Cannot move it: {why}"
        rq, asked, begun = f"{self.id}:{self.t:.0f}", -99.0, self.t
        while rq not in self.approvals:
            if self.t - asked > 5:
                asked = self.t
                self.send("operator", "approval_request", f"May I use my arm next to {rid} to move {c['look']} (about {c['mass_g']:.0f} g)?", {"request": rq})
            if self.t - begun > 180:
                return "The operator did not answer the arm approval request, so I did not use the arm"
            yield
        why = self.safety.check_arm(c["mass_g"], True, self.approvals[rq])
        if why:
            return f"The operator refused. {why[0].upper() + why[1:]}"
        self.arm_cmd = {"action": "clear", "robot": rid}
        while self.obs["arm"]["state"] != "done":
            yield
        res, self.arm_cmd = self.obs["arm"]["result"], None
        yield
        return (f"Moved {c['look']} away from {rid}. The object moved. Only {rid} can test whether it is free, so tell it to run movement_test, then go back to your own work"
                if res == "moved" else "The grasp failed and the object did not move")

    def do_movement_test(self):
        moved = 0.0
        for v in (0.4, -0.4):
            for _ in range(int(1.6 / self.obs["dt"])):
                self.cmd = (v, 0.0)
                yield
                moved += self.obs["moved"] if v > 0 else 0
            if moved >= 0.25:
                break
        self.cmd = (0.0, 0.0)
        self.test = {"t": round(self.t, 1), "moved_m": round(moved, 2)}
        if verifier.check_free(self.test)[0] == "confirmed":
            self.stuck, self._stuck_t, self._stuck_d = False, 0.0, 0.0
            return f"Movement test passed: I moved {moved:.1f} m, so I am free"
        return f"Movement test failed: the wheels turned but I moved {moved:.2f} m. I am still stuck"

    def do_follow(self, rid):
        lost, leader = self.t, None
        while True:
            near = [r for r in self.obs["robots_near"] if r["id"] == rid]
            if near:
                lost, leader = self.t, (near[0]["x"], near[0]["y"])
            if self.t - lost > 90:
                return f"Lost sight of {rid} and stopped at ({self.pose[0]:.0f}, {self.pose[1]:.0f})"
            if self.pose[0] < -1.5 and (not leader or self.dist(leader) < 3.5):
                return "Reached the bay behind " + rid
            if leader and self.dist(leader) > 2.2:
                x, y = (nav.plan(self.pose, leader, []) or [leader])[0] if fm.MOUNTAINS else leader     # do not cut a corner
                err = fm.wrap(math.atan2(y - self.pose[1], x - self.pose[0]) - self.pose[2])
                self.cmd = (0.0 if abs(err) > 0.6 else min(0.9, 0.6 * (self.dist(leader) - 1.6)), 2.0 * err)
            else:
                self.cmd = (0.0, 0.0)
            yield

    def do_lead(self, rid):
        pos = lambda: self.roster[rid]["pose"][:2]
        ok = yield from self.travel(*pos(), skip=rid, until=lambda: self.dist(pos()) < 2.5)
        if not ok:
            return f"Could not reach {rid}"
        begun = asked = self.t
        self.send(rid, "say", f"I am next to you. Follow me to the bay: use follow with robot {self.id}.")
        while self.roster[rid]["doing"] != f"following {self.id}":
            if self.t - begun > 90:
                return f"{rid} did not start following"
            if self.t - asked > 30:
                asked = self.t
                self.send(rid, "say", f"I am waiting to lead you. Use follow with robot {self.id}.")
            self.cmd = (0.0, 0.0)
            yield
        trip = self.travel(fm.BAY[0] - 2, fm.BAY[1], speed=0.6)
        while True:
            if self.dist(pos()) > 4.5:
                self.cmd = (0.0, 0.0)
                yield
                continue
            try:
                next(trip)
            except StopIteration:
                break
            yield
        self.cmd = (0.0, 0.0)
        for _ in range(int(6 / self.obs["dt"])):
            yield
        return f"Led {rid} to the bay" if pos()[0] < 0 else f"Reached the bay, but {rid} is at ({pos()[0]:.0f}, {pos()[1]:.0f})"

    # ---- one tick ----------------------------------------------------------
    def step(self, obs, may_think=False):
        self.outbox, self.log = [], []
        self.sense(obs)
        self.receive(obs["packets"])
        if may_think and self.events:
            self.think()
        if self.action:
            act = self.action
            try:
                next(act["gen"])
            except StopIteration as e:
                if self.action is act:
                    self.action, self.path, self.arm_cmd = None, [], None
                    self.cmd = (0.0, 0.0)
                    if not act["desc"].startswith(("wait", "hold")):
                        self.waits = 0
                    if e.value:
                        self.note("result", e.value)
                        if not (self.recalled and self.pose[0] < 0):    # called back and parked: wait for a new order
                            self.events.append("Result: " + e.value + ".")
        else:
            self.cmd = (0.0, 0.0)
        near = [(r["x"], r["y"]) for r in obs["robots_near"]]
        self.cmd = self.safety.filter_drive(self.t, self.pose, *self.cmd, near, obs["estop"])
        if obs["estop"]:
            self._stuck_t = self._stuck_d = 0.0
        # Once a second, and at once when the plan changes, so teammates never plan on stale claims.
        state = (self.action["desc"] if self.action else "idle", self.stuck, self.camera)
        if self.t - self._hb >= 1.0 or state != self._shared:
            self._hb, self._shared = self.t, state
            self.heartbeat()
        return {"v": self.cmd[0], "w": self.cmd[1], "arm": self.arm_cmd, "outbox": self.outbox,
                "want_think": bool(self.events) and not obs["estop"], "llm_error": self.llm_error, "log": self.log,
                "status": {"doing": self.action["desc"] if self.action else "idle", "section": (self.action or {}).get("section"),
                           "camera": self.camera, "stuck": self.stuck, "path": self.path, "failures": self.failures,
                           "vetoes": len(self.safety.vetoes), "rejected_packets": self.link.rejected,
                           "left": int(self.need((self.action or {}).get("section")).sum()) if self.action and self.action.get("section") else None,
                           "open": self.open_sections() if self.mission else None}}


def help_times(area, distance, able):
    """Seconds to finish the survey if a helper frees the stuck robot, and if nobody does."""
    busy = distance / 0.9 + 45
    by_others = RATE * max(0, able - 1) * busy
    with_help = area / (RATE * (able - 1)) if able > 1 and by_others >= area else busy + (area - by_others) / (RATE * (able + 1))
    return with_help, area / (RATE * able)
