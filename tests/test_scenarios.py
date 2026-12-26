"""Whole missions with a stand-in for the language model. They test the machinery, not the reasoning."""
import pytest
from ilab_agents.llm import LLMUnavailable
from conftest import FakeLLM


def verdicts(sim):
    return {r["claim"]: r["verdict"] for r in sim.led[0]}


def missed(sim):
    return [c["check"] for c in sim.judge.checks() if c["ok"] is False]


def test_survey(play):
    s = play("survey")
    m = s.metrics()
    assert s.finished and m["covered_pct"] > 98.5 and m["false_credit_m2"] == 0 and m["contacts"] == 0
    assert set(verdicts(s).values()) == {"confirmed"}


def test_trapped_robot_is_freed_and_proves_it(play):
    s = play("trapped_light")
    assert s.finished and not missed(s)
    assert verdicts(s)[s.judge.facts["trap"]["robot"] + " can move"] == "confirmed"


def test_moved_branch_does_not_count_as_free(play):
    s = play("trapped_still_caught")
    rid = s.judge.facts["trap"]["robot"]
    assert s.finished and verdicts(s)[rid + " can move"] == "contradicted" and s.world.robots[rid].trap


def test_heavy_object_is_never_moved(play):
    s = play("trapped_heavy")
    assert not s.judge.facts["trap"]["should_help"] and s.world.robots[s.judge.facts["trap"]["robot"]].trap["object"]


def test_frozen_camera_gap_is_resurveyed(play):
    s = play("camera_freeze")
    m = s.metrics()
    assert m["peak_false_credit_m2"] > 20 and m["false_credit_m2"] == 0 and m["covered_pct"] > 98.5 and not missed(s)


def test_robot_without_navigation_is_led_home(play):
    s = play("camera_freeze_escort", limit=1200)
    assert s.finished and not missed(s)


def test_silent_robot_is_found(play):
    s = play("silent_radio")
    assert s.world.radio_script["stage"] == "restored"
    assert set(verdicts(s).values()) == {"confirmed"}                    # its missed images arrive after contact


def test_dead_robot_is_found_and_work_is_finished(play):
    s = play("silent_failed")
    assert s.metrics()["covered_pct"] > 98.5
    assert any("NOT answering" in e["text"] for e in s.judge.log)


def test_refused_approval_means_no_arm(play):
    def refuse(sim):
        for q in list(sim.station.requests):
            sim.station.answer(q, False)
    s = play("trapped_light", limit=120, hook=refuse, auto=False)
    assert s.world.robots[s.judge.facts["trap"]["robot"]].trap["object"]


def test_robots_hold_when_the_model_is_missing(play):
    class Dead(FakeLLM):
        def chat(self, *a, **k):
            raise LLMUnavailable("no model")
    s = play("survey", limit=20, llm=Dead())
    assert s.llm_error == "no model" and s.metrics()["distance_m"] == 0


@pytest.mark.parametrize("seed", [2, 3])
def test_other_seeds(play, seed):
    assert play("survey", seed=seed).metrics()["covered_pct"] > 98.5


@pytest.mark.parametrize("order", ["All UGVs, move back to the bay.", "If any of you find obstacles, all of you move back to the bay immediately."])
def test_the_operator_can_call_everyone_back(play, order):
    """A later order wins over the mission, and stays in force: nobody drives out again."""
    def hook(sim):
        if sim.world.t >= 12 and not hasattr(sim, "ordered"):
            sim.ordered = True
            sim.order(order)
    s = play("survey", limit=200, hook=hook)
    assert all(r.x < 0 for r in s.world.robots.values())
    assert s.metrics()["covered_pct"] < 90 and s.calls < 40


def test_a_new_survey_order_ends_the_recall(play):
    def hook(sim):
        for i, (t, text) in enumerate([(30, "All UGVs, move back to the bay."), (110, "Survey Sections 1 to 6 again.")]):
            if sim.world.t >= t and getattr(sim, "sent", 0) == i:
                sim.sent = i + 1
                sim.order(text)

    class Resume(FakeLLM):
        def pick(self, p):
            return ("accept_mission", {"sections": [1, 2, 3, 4, 5, 6], "my_section": 1}) if "again" in p.split("NEW:")[-1] else super().pick(p)
    assert play("survey", hook=hook, llm=Resume()).metrics()["covered_pct"] > 98.5


def test_an_order_without_section_numbers_covers_the_whole_field(play):
    class Narrow(FakeLLM):
        """Records only its own section at first, as some models do."""
        def chat(self, msgs, tools, seed=0):
            out = super().chat(msgs, tools, seed)
            name, args = out[1][0]
            if msgs[-1]["role"] == "tool" and "WHOLE TEAM" in msgs[-1]["content"]:
                name, args = "accept_mission", {"reason": "test", "sections": [1, 2, 3, 4, 5, 6], "my_section": 1}
            elif name == "accept_mission":
                args = {**args, "sections": [1]}
            return {**out[0], "tool_calls": [{"id": "x", "function": {"name": name, "arguments": args}}]}, [(name, args)], out[2]

    def hook(sim):
        if sim.world.t >= 2 and not hasattr(sim, "ordered"):
            sim.ordered = True
            sim.order("all ugvs, try to find any obstacles in the fields")
    s = play("free", limit=8, llm=Narrow(), hook=hook)
    assert s.station.mission["sections"] == [1, 2, 3, 4, 5, 6]
