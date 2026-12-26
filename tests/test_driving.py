"""Robots meeting at close range. Only the driving code runs here: no missions and no language model."""
import math
import random
import pytest
from ilab_agents.agent import Agent
from ilab_agents.safety import SafetyMonitor
from ugv_sim.world import World

IDS = ["ugv_a", "ugv_b", "ugv_c"]


def drive(poses, start, seconds=75, seed=1):
    """Put robots at poses, let start(agents) give them something to do, and drive until all are done."""
    ids = IDS[:len(poses)]
    w = World(ids, seed)
    ag = {r: Agent({"id": r, "members": ["operator"] + ids}, llm=object()) for r in ids}
    for r, p in zip(ids, poses):
        w.robots[r].x, w.robots[r].y, w.robots[r].th = p
    n = 0
    while w.t < seconds and (n < 3 or any(a.action for a in ag.values())):
        w.tick()
        n += 1
        acts = {r: a.step(w.observe(r)) for r, a in ag.items()}
        if n == 2:
            start(ag)
        for r in ids:
            w.apply(r, acts[r])
            for q in ids:
                if q != r:
                    ag[q].receive(list(acts[r]["outbox"]))
    return w, ag


def go_to(goals):
    def start(ag):
        for a, g in zip(ag.values(), goals):
            if g:
                a.start("driving", a.do_drive(*g))
    return start


def arrived(w, goals):
    return all(g is None or math.dist((r.x, r.y), g) < 2.6 for r, g in zip(w.robots.values(), goals))


def test_the_head_on_meeting_that_failed_a_trial():
    goals = [(-5, 15), (83.8, 0.6)]
    w, _ = drive([(57.62, 10.81, 3.07), (57.11, 11.41, -0.38)], go_to(goals))
    assert arrived(w, goals) and not any(r.contacts for r in w.robots.values())


@pytest.mark.parametrize("kind", ["two", "parked", "three"])
def test_robots_pass_each_other(kind):
    rnd = random.Random(3)
    for seed in range(15):
        poses, goals = [], []
        turn = rnd.uniform(-math.pi, math.pi)
        for i in range(3 if kind == "three" else 2):                    # all cross the same point at about the same time
            t = turn + i * rnd.uniform(1.6, 2.4)
            d, s = rnd.uniform(3, 6), rnd.uniform(-.6, .6)
            poses.append((30 - d * math.cos(t) - s * math.sin(t), 15 - d * math.sin(t) + s * math.cos(t), t))
            goals.append((30 + 9 * math.cos(t), 15 + 9 * math.sin(t)))
        if kind == "parked":
            poses[1], goals[1] = (30, 15, 0), None
        w, _ = drive(poses, go_to(goals), 45, seed)
        assert arrived(w, goals), (kind, seed)
        assert not any(r.contacts for r in w.robots.values()), (kind, seed)


def test_leading_and_helping_still_get_close_enough():
    def lead(ag):
        a, b = ag.values()
        b.camera = "FAILED"
        b.start("following ugv_a", b.do_follow("ugv_a"))
        assert a.call("lead_to_bay", {"robot": "ugv_b"})[0]
    w, _ = drive([(20, 15, 0), (24, 13, 0)], lead, 90)
    assert all(r.x < 2 and not r.contacts for r in w.robots.values())

    a, b = drive([(38, 15, 3.1), (30, 15, 0)], lambda ag: ag["ugv_a"].start("x", quiet(ag["ugv_a"].travel(31.25, 15, skip="ugv_b"))))[0].robots.values()
    assert math.dist((a.x, a.y), (b.x, b.y)) < 1.8 and not a.contacts


def quiet(gen):
    yield from gen


def test_the_safety_layer_checks_the_whole_way_ahead():
    s = SafetyMonitor()
    v, _ = s.filter_drive(0, [0, 0, 0], 1.0, 0, [(0.35, 0.95)], False)  # clear at the start and the end, not in between
    assert v < 1
    assert s.filter_drive(0, [0, 0, 0], 1.0, 0, [(0.9, 0)], False)[0] == 0
    assert s.filter_drive(0, [0, 0, 0], 1.0, 0, [(-0.9, 0)], False)[0] == 1.0   # driving away is always allowed
