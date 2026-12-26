"""The global context: copies agree again after lost links, and what a lost robot shared is kept. No missions, no language model."""
import itertools
import numpy as np
from ilab_agents import fieldmap as fm
from ilab_agents.agent import Agent
from ilab_agents.context import TeamContext
from ugv_sim.probe import FINDS
from ugv_sim.station import Station

IDS = ["ugv_a", "ugv_b", "ugv_c"]
MEMBERS = ["operator"] + IDS
SURVEY = {"sections": [1, 2, 3], "text": "Survey", "stop": "", "since": 0, "stamp": [2.0, "ugv_a"]}


class Radio:
    """Agents and the operator's station with links that can be cut. Nobody drives or thinks."""

    def __init__(self):
        self.t, self.cut, self.off, self.said = 0.0, set(), set(), []
        self.station = Station(MEMBERS, "demo")
        self.ag = {r: self.boot(r) for r in IDS}

    def boot(self, r, boot=0):
        a = Agent({"id": r, "members": MEMBERS, "boot": boot}, llm=object())
        a.obs, a.pose = {"battery": 90, "robots_near": []}, [10.0 + 10 * IDS.index(r), 10, 0]
        return a

    def order(self, text, to="team"):
        self.station.order(text, to, self.t)

    def second(self, n=1):
        for _ in range(n):
            self.t += 1
            air, self.station.out = [("operator", p) for p in self.station.out], []
            for r in IDS:
                if r not in self.off:
                    self.ag[r].t, self.ag[r].outbox = self.t, []
                    self.ag[r].heartbeat()
                    air += [(r, p) for p in self.ag[r].outbox]
            hears = lambda x: [p for s, p in air if s != x and s not in self.off and frozenset((s, x)) not in self.cut]
            for r in IDS:
                if r not in self.off:
                    self.ag[r].receive(hears(r))
            self.station.step(self.t, hears("operator"))

    def isolate(self, r):
        self.cut |= {frozenset((r, x)) for x in MEMBERS if x != r}

    def facts(self, c):
        return [o["n"] for o in c.orders], c.mission, sorted((f["kind"], f["by"]) for f in c.finds), sorted(c.failed)


def test_merging_gives_the_same_result_in_any_order_and_when_repeated():
    parts = []
    for i in range(3):
        c = TeamContext()
        c.add_order({"n": i + 1, "to": "team", "t": i, "text": f"order {i}"})
        c.set_mission({**SURVEY, "stamp": [float(i), IDS[i]]})
        c.add_find(FINDS[i], IDS[i])
        c.set_coverage(IDS[i] + ":0", 5.0, fm.CELL_SECTION == i + 1, np.zeros(fm.N_CELLS, bool))
        parts.append(c.share())
    seen = set()
    for order in itertools.permutations(parts):
        c = TeamContext()
        for p in order + order:
            c.merge(p, "x")
        seen.add((tuple(o["n"] for o in c.orders), c.mission["stamp"][1], tuple(sorted(f["kind"] for f in c.finds)), int(c.covered().sum())))
    assert len(seen) == 1 and next(iter(seen))[:2] == ((1, 2, 3), "ugv_c")


def test_a_robot_that_was_out_of_range_catches_up_and_reacts_to_what_it_missed():
    n = Radio()
    n.second(2)
    n.isolate("ugv_b")
    n.order("Search. Come back once three are found in total.")
    n.second(2)
    n.ag["ugv_a"].team.set_mission({**SURVEY, "text": "Search. Come back once three are found in total.", "stop": "three are found in total"})
    n.ag["ugv_a"].add_debris(dict(FINDS[0]))
    n.ag["ugv_c"].add_debris(dict(FINDS[1]))
    n.second(40)
    b = n.ag["ugv_b"]
    assert not b.team.orders and not b.debris
    copy = {c["robot"]: c for c in n.station.context(n.t)["copies"]}
    assert copy["ugv_b"]["state"] == "old" and "1 order, 2 obstacles" in copy["ugv_b"]["why"] and copy["ugv_a"]["state"] == "ok"
    n.cut = {c for c in n.cut if c != frozenset(("ugv_b", "ugv_c"))}               # it hears only C, not A or the operator
    b.events.clear()
    n.second(2)
    assert n.facts(b.team) == n.facts(n.ag["ugv_a"].team) == n.facts(n.station.team)
    assert any("You missed an order" in e for e in b.events) and any("ugv_a found" in e for e in b.events) and any("2 in total" in e for e in b.events)
    n.cut.clear()
    n.second(5)
    assert all(c["state"] == "ok" for c in n.station.context(n.t)["copies"])


def test_what_a_lost_robot_covered_and_found_is_kept_even_by_a_robot_that_restarts():
    n = Radio()
    n.order("Survey")
    n.second(2)
    b = n.ag["ugv_b"]
    b.team.set_mission(SURVEY)
    b.first_frame[fm.CELL_SECTION == 2] = 0
    b.add_debris(dict(FINDS[2]))
    n.second(2)
    n.off.add("ugv_b")
    n.second(10)
    n.ag["ugv_c"] = n.boot("ugv_c", boot=9)                                       # empty memory, and B is gone
    n.second(2)
    c = n.ag["ugv_c"]
    assert c.need(2).sum() == 0 and c.debris[0]["by"] == "ugv_b" and c.mission["text"] == "Survey" and 2 not in c.open_sections()


def test_only_its_own_robot_can_withdraw_coverage_and_everyone_follows():
    n = Radio()
    n.ag["ugv_a"].first_frame[fm.CELL_SECTION == 1] = 0
    n.second(3)
    assert n.ag["ugv_c"].need(1).sum() == 0 or n.ag["ugv_c"].covered()[fm.CELL_SECTION == 1].all()
    n.ag["ugv_a"].first_frame[:] = -1
    n.second(3)
    assert not any(n.ag[r].covered().any() for r in IDS)                          # old rows relayed by B and C do not bring it back


def test_an_order_to_one_robot_is_everyones_knowledge_but_only_its_own_task():
    n = Radio()
    n.second(2)
    n.order("UGV-B, go to the bridge.", "ugv_b")
    n.second(2)
    a, b = n.ag["ugv_a"], n.ag["ugv_b"]
    assert len(a.team.orders) == 1 and a.order is None and not a.events
    assert b.order == "UGV-B, go to the bridge." and len([e for e in b.events if "bridge" in e]) == 1


def test_a_stuck_teammate_that_says_nothing_is_noticed_once():
    n = Radio()
    n.second(3)
    n.ag["ugv_b"].stuck = True
    n.second(15)
    a = n.ag["ugv_a"]
    a.watch_team()
    assert not any("stuck" in e for e in a.events)
    n.second(10)
    a.watch_team()
    a.watch_team()
    assert sum("ugv_b is stuck" in e for e in a.events) == 1
