"""Finding a silent teammate. Only sensing, driving and radio run here: no missions and no language model."""
import math
import numpy as np
from ilab_agents import fieldmap as fm
from ilab_agents.agent import Agent
from ugv_sim.world import World

IDS = ["ugv_a", "ugv_b", "ugv_c"]


class Team:
    """A in Section 5, B under the bridge, C far away. B's radio fails, and its power too unless radio_only."""

    def __init__(self, radio_only=False, b=(53, 13)):
        self.w = World(IDS)
        self.ag = {r: Agent({"id": r, "members": ["operator"] + IDS}, llm=object()) for r in IDS}
        for r, (x, y) in zip(IDS, [(63, 11), b, (80, 20)]):
            self.w.robots[r].x, self.w.robots[r].y = x, y
        self.run(3)
        for a in self.ag.values():
            a.team.add_order({"n": 1, "to": "team", "t": 0.0, "text": "Survey"})
            a.team.set_mission({"sections": [1, 2, 3, 4, 5, 6], "text": "Survey", "stamp": [1, "ugv_a"]})
        self.ag["ugv_b"].start("surveying Section 4", iter(lambda: None, 1), section=4)
        self.run(2)
        self.w.robots["ugv_b"].radio_off, self.w.robots["ugv_b"].powered = True, radio_only
        self.run(9)
        for a in self.ag.values():
            a.events.clear()

    def run(self, seconds, until=lambda: False):
        end = self.w.t + seconds
        while self.w.t < end and not until():
            self.w.tick()
            acts = {r: a.step(self.w.observe(r)) for r, a in self.ag.items() if self.w.robots[r].powered}
            for r, act in acts.items():
                self.w.apply(r, act)
                for q in acts:
                    if q != r and not self.w.robots[r].radio_off and not self.w.robots[q].radio_off:
                        self.ag[q].receive(list(act["outbox"]))

    def look(self, rid, x, y):
        a, said = self.ag[rid], []
        keep = a.note
        a.note = lambda kind, text, **k: (said.append((kind, k.get("to"), text)), keep(kind, text, **k))
        assert a.call("go_look", {"x": x, "y": y})[0]
        self.run(90, lambda: not a.action)
        a.note = keep
        return said


def test_a_dead_robot_is_reported_once_and_the_search_ends():
    t = Team()
    said = t.look("ugv_a", 53, 12)
    told = [m for kind, to, m in said if kind == "say" and to == "operator"]
    assert len(told) == 1 and "(53, 13)" in told[0] and "did not move or answer" in told[0] and "probably" in told[0] and "recovery" in told[0]
    assert any("NOT answering" in m for kind, _, m in said if kind == "result")
    t.run(3)
    c = t.ag["ugv_c"]
    assert any("ugv_a found ugv_b" in e for e in c.events)
    assert "ugv_b: FOUND, NOT WORKING" in c.situation() and "Section 4: FREE" in c.situation() and 4 in c.free_sections()
    t.run(160)                                                          # past the search limit
    assert not any("search limit" in e for a in ("ugv_a", "ugv_c") for e in t.ag[a].events)
    assert not [m for kind, to, m in t.look("ugv_c", 53, 12) if to == "operator"]


def test_a_found_robot_does_not_stop_the_next_search():
    t = Team()
    t.look("ugv_a", 53, 12)
    t.look("ugv_a", 66, 22)
    assert math.dist((t.w.robots["ugv_a"].x, t.w.robots["ugv_a"].y), (66, 22)) < 2
    t.ag["ugv_a"].down.clear()                                          # and neither does one that is close but not judged yet
    t.w.robots["ugv_a"].x, t.w.robots["ugv_a"].y = 55, 11.5
    t.look("ugv_a", 66, 22)
    assert math.dist((t.w.robots["ugv_a"].x, t.w.robots["ugv_a"].y), (66, 22)) < 2


def test_a_robot_seen_from_far_away_is_not_declared_dead():
    t = Team(b=(38, 20))
    t.w.robots["ugv_a"].x, t.w.robots["ugv_a"].y = 46, 20
    said = t.look("ugv_a", 46, 20)
    assert "too far to tell" in said[-1][2] and not t.ag["ugv_a"].down and not any(to == "operator" for _, to, _ in said)


def test_a_robot_that_answers_again_is_no_longer_down():
    t = Team()
    t.look("ugv_a", 53, 12)
    t.run(2)
    t.w.robots["ugv_b"].radio_off, t.w.robots["ugv_b"].powered = False, True
    t.run(4)
    assert not t.ag["ugv_a"].down and not t.ag["ugv_c"].down and t.ag["ugv_c"].alive("ugv_b")
    assert any("answering again" in e for e in t.ag["ugv_c"].events)


def test_the_teams_view_of_coverage_is_unchanged_by_a_report():
    a = Team().ag["ugv_a"]
    before = a.need(4).sum()
    a.report_down("ugv_b", 53, 13, 2.0, 7)
    assert a.need(4).sum() == before and np.array_equal(a.need(), a.need() & fm.OBSERVABLE)
