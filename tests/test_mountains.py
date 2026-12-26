"""The map with U-shaped mountains. Only driving and sensing run here: no missions and no language model."""
import math
import numpy as np
import pytest
from ilab_agents import fieldmap as fm, nav, prompts
from ilab_agents.agent import Agent
from ilab_agents.safety import SafetyMonitor
from ugv_sim.scenarios import SCENARIOS
from ugv_sim.sim import LocalAgent, ROBOTS, Simulation
from ugv_sim.world import World

INSIDE, SOUTH = (53.0, 12.0), (53.0, 4.0)


@pytest.fixture(autouse=True)
def back_to_the_open_field():
    yield
    fm.use("field")


def drive(poses, start, seconds, stop=lambda w, ag: False, map="mountains"):
    ids = ROBOTS[:len(poses)]
    w = World(ids, 1, map)
    ag = {r: Agent({"id": r, "members": ["operator"] + ids, "map": map}, llm=object()) for r in ids}
    for r, p in zip(ids, poses):
        w.robots[r].x, w.robots[r].y, w.robots[r].th = p
    n = 0
    while w.t < seconds and (n < 3 or any(a.action for a in ag.values())) and not stop(w, ag):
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
        for r in w.robots.values():
            assert not any(fm.inside(m, r.x, r.y) for m in fm.MOUNTAINS), f"{r.id} is on the mountain"
    return w, ag


def test_the_inside_is_near_in_a_straight_line_but_far_to_drive():
    fm.use("mountains")
    assert math.dist(INSIDE, SOUTH) == 8 and nav.distance(SOUTH, INSIDE) > 45
    way = [SOUTH] + nav.plan(SOUTH, INSIDE, [])
    assert max(y for _, y in way) > 25                                      # over the open north end
    fm.use("field")
    assert nav.distance(SOUTH, INSIDE) == 8


@pytest.mark.parametrize("a,b", [(SOUTH, INSIDE), (INSIDE, SOUTH), ((-5, 15), INSIDE), ((70, 15), (30, 15)), (INSIDE, (-5, 15))])
def test_a_robot_drives_around(a, b):
    w, ag = drive([(*a, 0.0)], lambda ag: ag["ugv_a"].start("driving", ag["ugv_a"].do_drive(*b)), 200)
    r = w.robots["ugv_a"]
    assert math.dist((r.x, r.y), b) < 1 and not r.contacts


def test_goals_on_the_mountain_are_refused_and_radio_passes():
    fm.use("mountains")
    assert "mountains" in SafetyMonitor().check_goal(45.5, 15) and SafetyMonitor().check_goal(*INSIDE) is None
    w = World(ROBOTS, 1, "mountains")
    w.robots["ugv_a"].x, w.robots["ugv_a"].y = INSIDE
    w.robots["ugv_b"].x, w.robots["ugv_b"].y = SOUTH
    assert sum(w.linked("ugv_a", "ugv_b") for _ in range(200)) > 180
    assert not fm.line_clear(*INSIDE, *SOUTH)                               # a camera does not see through


@pytest.mark.parametrize("s,start", [(3, (30, 15)), (4, (40, 5)), (4, (53, 28)), (5, (62, 28)), (5, (58, 4))])
def test_every_section_beside_and_inside_the_u_can_be_surveyed(s, start):
    w, ag = drive([(*start, 0.0)], lambda ag: ag["ugv_a"].start(f"surveying Section {s}", ag["ugv_a"].do_survey(s), section=s), 420)
    a, cells = ag["ugv_a"], (fm.CELL_SECTION == s) & fm.OBSERVABLE
    assert not a.action and a.covered()[cells].mean() > 0.985 and not w.robots["ugv_a"].contacts
    assert w.robots["ugv_a"].odo < 160                                      # both sides of the wall, but only one trip round it


def test_ground_under_the_mountains_does_not_count():
    fm.use("field")
    before = fm.OBSERVABLE.sum()
    fm.use("mountains")
    area = (before - fm.OBSERVABLE.sum()) * fm.CELL_AREA
    assert 100 < area < 140 and not fm.OBSERVABLE[(fm.CX > 44.5) & (fm.CX < 46.5) & (fm.CY > 8) & (fm.CY < 24)].any()


@pytest.mark.parametrize("map", list(fm.MAPS))
def test_the_radio_fault_of_task_3_can_happen_on_both_maps(map):
    def stop(w, ag):
        w.radio_script = w.radio_script or {"stage": "armed", "fail": False}
        return w.radio_script["stage"] == "off"
    w, ag = drive([(40, 5, 0.0)], lambda ag: ag["ugv_a"].start("surveying Section 4", ag["ugv_a"].do_survey(4), section=4), 300, stop, map)
    assert w.radio_script["stage"] == "off" and fm.inside(fm.BRIDGE, *w._place("ugv_a"))


def test_a_teammate_reaches_a_silent_robot_inside_and_restores_the_link():
    def begin(ag):
        ag["ugv_a"].start("going to look", ag["ugv_a"].do_look(53, 12))

    def stop(w, ag):
        if not w.radio_script:
            w.radio_script = {"stage": "off", "fail": False, "robot": "ugv_b", "at": 0.0}
            w.robots["ugv_b"].radio_off = True
        return w.radio_script["stage"] == "restored"
    w, _ = drive([(30, 5, 0.0), (53, 14.5, 0.0)], begin, 150, stop)
    assert w.radio_script["stage"] == "restored" and not any(r.contacts for r in w.robots.values())


def test_a_robot_is_led_out_of_the_u():
    def begin(ag):
        ag["ugv_a"].roster["ugv_b"]["doing"] = "following ugv_a"
        ag["ugv_b"].start("following ugv_a", ag["ugv_b"].do_follow("ugv_a"))
        ag["ugv_a"].start("leading ugv_b to the bay", ag["ugv_a"].do_lead("ugv_b"))
    w, _ = drive([(53, 13.5, 1.5), (53, 11.5, 1.5)], begin, 300)
    assert w.robots["ugv_b"].x < 0 and not any(r.contacts for r in w.robots.values())


@pytest.mark.parametrize("map", list(fm.MAPS))
@pytest.mark.parametrize("name", list(SCENARIOS))
def test_every_scenario_starts_on_both_maps_and_its_fault_fires(name, map):
    sim = Simulation({r: LocalAgent(object()) for r in ROBOTS}, name, map=map)
    sim.status = {r: {"left": 150, "section": 4, "stuck": False, "doing": "x"} for r in ROBOTS}      # as if a robot were half through its section
    for r in ROBOTS:
        sim.world.observe(r)
    sim.scripted_faults()
    want = sim.spec.get("fault")
    robots = sim.world.robots.values()
    assert sim.world.radio_script is not None if "radio" in sim.spec else any(r.trap or r.frozen for r in robots) if want else not any(r.trap for r in robots)
    assert sim.cfg("ugv_a")["map"] == map == fm.MAP


def test_the_model_is_told_about_the_mountains_only_on_that_map():
    a = Agent({"id": "ugv_a", "members": ["operator", *ROBOTS]}, llm=object())
    assert "MOUNTAINS" not in prompts.system() and "{MAP}" not in prompts.system()
    a = Agent({"id": "ugv_a", "members": ["operator", *ROBOTS], "map": "mountains"}, llm=object())
    assert "only be entered from the north" in prompts.system()
    a.pose = [53.0, 4.0, 0.0]
    assert a.drive_dist(INSIDE) > 45 and "inside the U" in fm.where(*INSIDE)
