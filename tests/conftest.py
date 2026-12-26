"""A stand-in for the language model, so mechanics can be tested in seconds. Never used by the simulator."""
import asyncio
import re
import sys
import pathlib
import pytest
sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
from ugv_sim.sim import LocalAgent, ROBOTS, Simulation


class FakeLLM:
    """Picks tools from the prompt text with a few fixed patterns."""
    model = "fake"

    def __init__(self, help_stuck=True):
        self.help_stuck, self.prompts = help_stuck, []

    def tool_reply(self, msg, name, text):
        return {"role": "tool", "content": text}

    def pick(self, p):
        new, state = p.split("\nNEW:\n")[-1], p.split("\nNEW:\n")[0]
        free = re.findall(r"Section (\d): FREE", state)
        if "Order from the operator" in new and "Mission:" not in state:
            return "accept_mission", {"sections": [1, 2, 3, 4, 5, 6], "my_section": 1}
        if "LATEST ORDER" in state and ("if any" not in state or "found: nothing" not in state):
            return ("wait", {"seconds": 30}) if "have returned to the bay" in state else ("return_to_bay", {})
        if "camera self-check" in new:
            return "check_camera", {}
        if "has been moved away" in new or "asks for a movement test" in new:
            return "movement_test", {}
        if "I am stuck" in new:
            return "share_image", {"to": "team"}
        if "Image from" in new and self.help_stuck and "nearest able robot is you" in state:
            return "clear_obstruction", {"robot": re.search(r"Image from (ugv_.)", new)[1]}
        m = re.search(r"ALERT: (ugv_.) has been silent.*?position \((-?\d+), (-?\d+)\)", new)
        if m and "looking at" not in state.split("\nugv_", 1)[-1]:
            return "go_look", {"x": 53, "y": 12}
        if "Follow me to the bay" in new:
            return "follow", {"robot": re.search(r"with robot (ugv_.)", new)[1]}
        if "Doing now: nothing" not in state:
            return "continue_current", {}
        if "STUCK until" in state or "CANNOT NAVIGATE" in state:
            return "wait", {"seconds": 60}
        lost = re.search(r"(ugv_.): .*camera FAILED", state)
        if lost and not free:
            return "lead_to_bay", {"robot": lost[1]}
        if free and "Camera OK" in state:
            near = min(free, key=lambda s: float(re.search(rf"Section {s}: .*?(\d+) m away", state)[1]))
            return "survey_section", {"section": int(near)}
        return "return_to_bay", {}

    def chat(self, msgs, tools, seed=0):
        last = msgs[-1]
        if last["role"] == "tool":
            if "froze" in last["content"]:
                name, args = "withdraw_coverage", {}
            elif "already leading" in last["content"]:
                name, args = "return_to_bay", {}
            else:
                name, args = ("return_to_bay", {}) if "REFUSED" not in last["content"] else ("wait", {"seconds": 20})
        else:
            self.prompts.append(last["content"])
            name, args = self.pick(last["content"])
        args = {"reason": "test", **args}
        return {"role": "assistant", "content": "", "tool_calls": [{"id": "x", "function": {"name": name, "arguments": args}}]}, [(name, args)], {"seconds": 0.001, "tokens": 1}


def run(scenario, limit=900, llm=None, seed=1, hook=None, auto=True):
    llm = llm or FakeLLM()
    sim = Simulation({r: LocalAgent(llm) for r in ROBOTS}, scenario, seed, auto_approve=auto)

    async def go():
        await sim.start()
        while not sim.finished and sim.world.t < limit:
            await sim.tick()
            if hook:
                hook(sim)
    asyncio.run(go())
    return sim


@pytest.fixture
def play():
    return run
