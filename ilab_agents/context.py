"""Global context: what the whole team must know. Every robot and the operator's station keep their own copy.

There is no central server. Each heartbeat carries the sender's copy, and merge() adds what the receiver
did not know. Merging is safe to repeat and works in any order, so copies agree again after a lost link,
and what a lost robot had shared survives in the others. Each kind of fact has one rule for conflicts:

  orders     numbered by the operator's station; all are kept, and a higher number is newer
  mission    the newest record of the survey order wins
  finds      added, never removed; the same object seen twice counts once
  failed     a silent teammate that somebody found; dropped when that robot is heard after that
  coverage   one row per robot, written only by that robot; its newest row wins, so it can also withdraw

Local context (position, camera, current action, recent decisions) stays in agent.py. Of that, a robot
shares only a short status about itself.
"""
import math
import numpy as np
from . import fieldmap as fm

SAME_M = 1.5                        # two sightings of one kind closer than this are the same object


class TeamContext:
    def __init__(self):
        self.orders, self.mission, self.finds, self.failed = [], None, [], {}
        self.coverage = {}          # "robot:boot" -> {"v": time, "mask": covered cells, "skip": cells it cannot see}

    # ---- changing it -------------------------------------------------------
    def add_order(self, order):
        """order: {n, to, t, text}. True if it is new."""
        if any(o["n"] == order["n"] for o in self.orders):
            return False
        self.orders = sorted(self.orders + [order], key=lambda o: o["n"])
        return True

    def set_mission(self, mission):
        """True if this replaces what was known."""
        if not mission or (self.mission and mission["stamp"] <= self.mission["stamp"]):
            return False
        self.mission = mission
        return True

    def find(self, item):
        """The known find that this sighting belongs to, or None."""
        return next((d for d in self.finds if d["kind"] == item["kind"] and math.hypot(d["x"] - item["x"], d["y"] - item["y"]) < SAME_M), None)

    def add_find(self, item, by):
        """True if the team did not know this object yet."""
        if self.find(item):
            return False
        self.finds.append({**item, "by": item.get("by") or by})
        return True

    def set_coverage(self, key, v, mask, skip):
        old = self.coverage.get(key)
        if not old or v > old["v"]:
            self.coverage[key] = {"v": v, "mask": mask, "skip": skip}

    # ---- sharing it --------------------------------------------------------
    def share(self):
        return {"orders": self.orders[-20:], "mission": self.mission, "finds": self.finds[-60:], "failed": self.failed,
                "coverage": {k: {"v": r["v"], "mask": fm.pack(r["mask"]), "skip": fm.pack(r["skip"])} for k, r in self.coverage.items()}}

    def merge(self, other, by):
        """Take in a copy received from `by`. Returns what was new, as (kind, value), for the receiver to react to.

        A report of a failed robot is returned but not stored, because only the receiver knows if it heard that robot since.
        """
        new = [("order", o) for o in other["orders"] if self.add_order(o)]
        if self.set_mission(other["mission"]):
            new.append(("mission", self.mission))
        new += [("find", self.finds[-1]) for i in other["finds"] if self.add_find(i, by)]
        new += [("failed", (rid, seen)) for rid, seen in other["failed"].items() if rid not in self.failed]
        for key, r in other["coverage"].items():
            self.set_coverage(key, r["v"], fm.unpack(r["mask"]), fm.unpack(r["skip"]))
        return new

    # ---- reading it --------------------------------------------------------
    def covered(self, but=None):
        return self._union("mask", but)

    def unobservable(self, but=None):
        return self._union("skip", but)

    def _union(self, part, but):
        out = np.zeros(fm.N_CELLS, bool)
        for key, r in self.coverage.items():
            if key != but:
                out |= r[part]
        return out

    def missing_in(self, other):
        """What a received copy lacks, in words. Coverage changes every second, so it is not compared."""
        there = {o["n"] for o in other["orders"]}
        lacks = [(sum(o["n"] not in there for o in self.orders[-20:]), "order"),
                 (sum(not any(d["kind"] == f["kind"] and math.hypot(d["x"] - f["x"], d["y"] - f["y"]) < SAME_M for d in other["finds"])
                      for f in self.finds[-60:]), "obstacle"),
                 (sum(r not in other["failed"] for r in self.failed), "failed robot")]
        words = [f"{n} {what}{'s' if n > 1 else ''}" for n, what in lacks if n]
        if self.mission and (not other["mission"] or other["mission"]["stamp"] < self.mission["stamp"]):
            words.append("the current mission")
        return words
