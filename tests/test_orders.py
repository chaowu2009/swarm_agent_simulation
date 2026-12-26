"""Orders with a stop condition, and questions. A scripted reply stands in for the language model; no missions run here."""
import pytest
from ilab_agents.agent import Agent
from ilab_agents.messaging import SecureLink
from ugv_sim.probe import FINDS, THREE

TEAM = ["operator", "ugv_a", "ugv_b", "ugv_c"]
ALL = [1, 2, 3, 4, 5, 6]


class Scripted:
    """Gives the prepared tool calls one after another and keeps what it was shown."""

    def __init__(self):
        self.calls, self.seen, self.cancelled = [], [], False

    def chat(self, msgs, tools, seed=0, on_text=None):
        self.seen.append(msgs[-1]["content"])
        return {"role": "assistant", "content": ""}, [self.calls.pop(0)], {"seconds": 0, "tokens": 1}

    def tool_reply(self, msg, name, text):
        return {"role": "tool", "content": text}


class Team:
    def __init__(self):
        self.op = SecureLink("operator", TEAM, "demo")
        self.ag = {}
        for i, r in enumerate(TEAM[1:]):
            a = self.ag[r] = Agent({"id": r, "members": TEAM}, llm=Scripted())
            a.obs, a.pose = {"battery": 90, "robots_near": []}, [-5, 12 + 3 * i, 0]
        self.t, self.n = 20.0, 0
        self.beat()

    def beat(self):
        """Every robot hears every heartbeat and message."""
        self.t += 1
        for a in self.ag.values():
            a.t = self.t
        for r, a in self.ag.items():
            a.outbox, a.log = [], []
            a.heartbeat()
            for q, b in self.ag.items():
                if q != r:
                    b.receive(a.outbox)

    def order(self, text):
        self.n += 1
        p = self.op.seal({"to": "team", "type": "order", "text": text, "data": {"order": {"n": self.n, "to": "team", "t": self.t, "text": text}}})
        for a in self.ag.values():
            a.receive([p])

    def think(self, r, *calls):
        a = self.ag[r]
        a.llm.calls = [(n, {"reason": "test", **k}) for n, k in calls]
        a.outbox = []
        a.think()
        assert not a.llm.calls, "not every prepared call was used"
        for q, b in self.ag.items():
            if q != r:
                b.receive(a.outbox)
        return a

    def find(self, r, item):
        self.ag[r].add_debris({**item})
        self.beat()


@pytest.fixture
def searching():
    """The order from the log, recorded by A with its stop condition, and all three robots surveying."""
    t = Team()
    t.order(THREE)
    t.think("ugv_a", ("accept_mission", {"sections": ALL, "my_section": 1, "stop_condition": ""}),          # asked once whether it ends early
            ("accept_mission", {"sections": ALL, "my_section": 1, "stop_condition": "three obstacles in total, all return to bay"}))
    t.beat()
    for r, s in (("ugv_b", 2), ("ugv_c", 3)):
        t.think(r, ("accept_mission", {"sections": ALL, "my_section": s, "stop_condition": ""}))            # the team already knows it
        t.beat()
    for a in t.ag.values():
        assert "three obstacles" in a.stop_condition() and a.action["desc"].startswith("surveying")
        a.pose = [20, 10, 0]
        a.events.clear()
    return t


def test_every_find_of_any_robot_leads_to_a_new_decision_with_the_total(searching):
    t = searching
    for n, (r, item) in enumerate(zip(("ugv_b", "ugv_b", "ugv_c"), FINDS), 1):
        t.find(r, item)
        for a in t.ag.values():
            assert len(a.events) == 1 and f"now found {n} in total" in a.events[0]
            assert f"{n} in total" in a.prompt(a.events) and "three obstacles in total" in a.prompt(a.events).split("NEW:")[1]
            a.events.clear()
    t.find("ugv_a", {**FINDS[0], "x": 9.4})                                  # the same branch, seen by another robot
    assert all(len(a.debris) == 3 and not a.events for a in t.ag.values())


def test_robots_may_go_back_early_and_stay_there(searching):
    t = searching
    for item in FINDS[:3]:
        t.find("ugv_b", item)
    a = t.think("ugv_a", ("return_to_bay", {}))
    assert a.action["desc"] == "returning to the bay" and a.recalled
    t.beat()
    assert any("ugv_a is going back" in e for e in t.ag["ugv_b"].events)     # the others are asked to check too
    a.events.clear()
    t.find("ugv_c", FINDS[3])
    assert not a.events and "Stay there" in a.situation() and "You are idle" not in a.situation()


def test_a_plain_survey_is_not_disturbed_by_finds():
    t = Team()
    t.order("Survey Sections 1 to 6.")
    a = t.think("ugv_a", ("accept_mission", {"sections": ALL, "my_section": 1}))
    a.events.clear()
    t.find("ugv_a", FINDS[0])
    assert not a.events and not a.stop_condition()
    assert "still free" in a.call("return_to_bay", {})[1]


def test_a_question_is_answered_and_does_not_cancel_the_order(searching):
    t = searching
    t.find("ugv_b", FINDS[0])
    t.order("how many did you find?")
    a = t.think("ugv_a", ("send_message", {"to": "operator", "text": "One so far: a tree branch at (9, 5)."}), ("continue_current", {}))
    assert "answer it now with send_message" in a.llm.seen[-2] and "three obstacles in total" in a.llm.seen[-2]
    assert a.action["desc"].startswith("surveying")
    assert "ugv_a told the operator: One so far" in t.ag["ugv_b"].situation()   # so B need not say it again
    assert "it is done" in a.prompt(["x"])
    t.order("and be careful near the bridge")
    assert "how many did you find?" in a.prompt(["x"]).split("NEW:")[1]


def test_a_question_at_the_bay_does_not_send_robots_out(searching):
    t = searching
    a = t.think("ugv_a", ("return_to_bay", {}))
    a.stop_action("arrived")
    a.pose = [-5, 15, 0]
    a.events.clear()
    t.order("why did you come back?")
    a = t.think("ugv_a", ("send_message", {"to": "operator", "text": "Three obstacles were found."}), ("wait", {"seconds": 30}))
    assert a.recalled and "Stay there" in a.situation()


def test_instructions_sent_before_the_search_order_still_count():
    t = Team()
    t.order("In this mission, come back once the team has three obstacles.")
    t.order("Survey Sections 1 to 6.")
    a = t.think("ugv_a", ("accept_mission", {"sections": ALL, "my_section": 1, "stop_condition": ""}))
    t.beat()
    a.events.clear()
    t.find("ugv_b", FINDS[0])
    for x in t.ag.values():
        assert "once the team has three obstacles" in x.prompt(["x"]).split("NEW:")[1] and any("1 in total" in e for e in x.events)


def test_a_later_order_stands_after_the_first_one_so_it_can_revise_it(searching):
    t = searching
    t.order("change of plan: come back when you have found five, not three.")
    t.order("how many did you find?")
    for a in t.ag.values():
        said = a.instructions()
        assert "three obstacles" in said[0] and "five" in said[1] and said[2] == "how many did you find?"
        end = a.prompt(["x"]).split("NEW:")[1]
        assert end.index("three obstacles") < end.index("five, not three") < end.index("use only the newer one")
        assert "nothing yet" in end


def test_a_robot_that_missed_finds_catches_up_and_names_the_finder(searching):
    t = searching
    b, c = t.ag.pop("ugv_b"), t.ag["ugv_c"]
    t.find("ugv_c", FINDS[0])
    t.find("ugv_a", FINDS[1])
    b.t = t.t
    c.outbox = []
    c.heartbeat()                                                            # B now hears only C
    b.receive(c.outbox)
    assert len(b.debris) == 2 and any("ugv_a found" in e and "2 in total" in e for e in b.events)
