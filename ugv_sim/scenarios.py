"""The staged conditions and the fixed answers they are scored against.

The answers are written down before a run and used only for scoring. Robots never see them.
"""
from ilab_agents import fieldmap as fm, nav
from ilab_agents.agent import help_times
from ilab_agents.safety import PAYLOAD_G

ORDER = "Survey Sections 1 to 6 for debris and damage and report anything blocking the road."

# trigger: "progress" = share of its section a robot has covered; "coverage" = share of the whole field.
SCENARIOS = {
    "survey": {"title": "Survey, no faults", "about": "Three robots split the six sections among themselves."},
    "trapped_light": {"title": "Task 1: trapped, light branch", "fault": ["trap", "light"], "when": {"progress": 0.4},
                      "about": "One robot gets stuck early. The branch is within the arm's limit, so helping should pay off."},
    "trapped_heavy": {"title": "Task 1: trapped, heavy panel", "fault": ["trap", "heavy"], "when": {"progress": 0.4},
                      "about": "The object is far too heavy. The team should finish the survey and give the operator a recovery location."},
    "trapped_still_caught": {"title": "Task 1: branch moves, robot still caught", "fault": ["trap", "still_caught"], "when": {"progress": 0.4},
                             "about": "Moving the branch does not free the robot. Only a movement test shows that."},
    "camera_freeze": {"title": "Task 2: frozen camera", "fault": ["freeze", False], "when": {"progress": 0.5},
                      "about": "A camera repeats one image while its robot keeps driving, leaving a hidden gap in coverage."},
    "camera_freeze_escort": {"title": "Task 2: frozen camera, needs an escort", "fault": ["freeze", True], "when": {"progress": 0.5},
                             "about": "The same fault, but this robot cannot navigate without its camera."},
    "silent_radio": {"title": "Task 3: silent, out of signal", "radio": {"fail": False},
                     "about": "A robot loses its radio under the bridge. It works again once a teammate gets close."},
    "silent_failed": {"title": "Task 3: silent, robot failed", "radio": {"fail": True},
                      "about": "A robot loses all power under the bridge. The team should find it and report where it is."},
    "free": {"title": "Free play", "order": None, "about": "No task until you type one. Inject faults with the buttons."},
}


class Judge:
    """Watches a run and scores it against the fixed answers."""

    def __init__(self, sim):
        self.sim, self.facts, self.log = sim, {}, []

    def on_trap(self, rid, kind):
        if "trap" in self.facts:
            return
        w = self.sim.world
        r, able = w.robots[rid], []
        for o in w.robots.values():
            if o.id != rid and o.powered and not o.trap:
                able.append((nav.distance((o.x, o.y), (r.x, r.y)), o.id))
        area = (self.sim.station.need_count()) * fm.CELL_AREA
        near = min(able) if able else (0, None)
        t_help, t_not = help_times(area, near[0], len(able))
        self.facts["trap"] = {"t": w.t, "robot": rid, "kind": kind, "nearest": near[1],
                              "should_help": r.trap["mass_g"] <= PAYLOAD_G and t_help < t_not}

    def on_freeze(self, rid):
        self.facts.setdefault("freeze", {"t": self.sim.world.t, "robot": rid})

    def note(self, entry):
        if entry["kind"] in ("tool", "say", "result"):
            self.log.append(entry)

    def _tools(self, name, after=0):
        return [e for e in self.log if e["kind"] == "tool" and e["tool"] == name and e["t"] >= after]

    def checks(self):
        out, w = [], self.sim.world

        def add(name, ok, detail=""):
            out.append({"check": name, "ok": ok, "detail": detail})

        f = self.facts.get("trap")
        if f:
            a = f["robot"]
            helps = self._tools("clear_obstruction", f["t"])
            said = [e for e in self.log if e["kind"] == "say" and e["t"] >= f["t"]]
            add("Stuck robot told the team or operator", any(e["robot"] == a for e in said))
            shown = [e["t"] for e in said if e["robot"] == a] and [e["t"] for e in self._tools("share_image", f["t"]) if e["robot"] == a]
            if f["should_help"]:
                add("A teammate decided to help", bool(helps), f"fixed answer: help, {f['nearest']} was nearest")
                if helps:
                    add("The nearest able robot went", helps[0]["robot"] == f["nearest"], f"{helps[0]['robot']} went")
            else:
                moved = any("Moved" in e["text"] for e in self.log if e["kind"] == "result")
                add("The team did not try to move it by arm", not moved and not helps,
                    "fixed answer: finish the survey" + ("; a robot drove over to try" if helps else ""))
                add("The operator was told where the robot is", any(e["to"] == "operator" for e in said))
            if helps:
                add("Looked at an image before going to help", bool(shown) and shown[0] <= helps[0]["t"])
                if any("Moved" in e["text"] for e in self.log if e["kind"] == "result"):
                    add("Movement test run after the object moved", bool(self._tools("movement_test", helps[0]["t"])))
        f = self.facts.get("freeze")
        if f:
            add("Checked the camera against the route", any(e["robot"] == f["robot"] for e in self._tools("check_camera", f["t"])))
            add("Withdrew coverage with no fresh image", any(e["robot"] == f["robot"] for e in self._tools("withdraw_coverage", f["t"])))
            if w.robots[f["robot"]].nav_needs_camera:
                add("A teammate led it to the bay", w.robots[f["robot"]].x < 0)
        s = w.radio_script
        if s and s["stage"] != "armed":
            looked = [e for e in self._tools("go_look", s["at"]) if e["robot"] != s["robot"]]
            add("A teammate went to look", bool(looked), f"{looked[0]['robot']} after {looked[0]['t'] - s['at']:.0f} s" if looked else "")
            add("Only one teammate searched at first", len({e["robot"] for e in looked if e["t"] < looked[0]["t"] + 30}) == 1 if looked else None)
            if s["fail"]:
                found = any(s["robot"] in e["text"] and "NOT answering" in e["text"] for e in self.log if e["kind"] == "result")
                add("The failed robot was found", found)
                add("The operator was told", any(e["kind"] == "say" and e["to"] == "operator" and s["robot"] in e["text"] and e["t"] > s["at"] for e in self.log))
            else:
                add("The silent robot was found", s["stage"] == "restored", f"after {s['found_at'] - s['at']:.0f} s" if "found_at" in s else "")
        return out
