"""One robot's agent as a small web service. Each robot container runs this."""
import asyncio
import os
from aiohttp import web
from . import console, prompts
from .agent import Agent
from .llm import LLM, LLMUnavailable
from .tools import schemas

state = {"agent": None, "ready": os.environ.get("WARM_UP") != "1", "error": None}


async def reset(req):
    cfg = await req.json()
    cfg["secret"] = os.environ.get("TEAM_SECRET", cfg.get("secret", "demo"))
    if state["agent"]:
        state["agent"].llm.cancel()                     # a new run must not wait for the last one's answer
    state["agent"] = Agent(cfg)
    return web.json_response({"model": state["agent"].llm.model})


async def step(req):
    agent, body = state["agent"], await req.json()
    if agent is None:
        return web.json_response({"error": "not started"}, status=409)
    if body["may_think"]:
        out = await asyncio.to_thread(agent.step, body["obs"], True)
    else:
        out = agent.step(body["obs"], False)
    return web.json_response(out)


async def stop(_):
    if state["agent"]:
        state["agent"].llm.cancel()
    state["agent"] = None
    return web.json_response({})


async def ready(_):
    return web.json_response({"ready": state["ready"], "model": LLM().model, "error": state["error"]})


async def tools(_):
    return web.json_response(schemas())


async def warm(_):
    """Load the model and let it read the fixed instructions before the first mission, so Start feels quicker."""
    def run():
        llm = LLM()
        console.line("model", 0, "WARM-UP", f"loading {llm.model} and reading the instructions. This can take a minute or two" if llm.api == "ollama" else
                     f"checking {llm.model} at {llm.base}")
        try:
            stats = llm.chat([{"role": "system", "content": prompts.system()}, {"role": "user", "content": "Call wait with 10 seconds."}], schemas())[2]
            console.line("model", 0, "WARM-UP", f"ready after {stats['seconds']:.0f} s: {stats['timing']}")
        except LLMUnavailable as e:
            state["error"] = str(e)
            console.line("model", 0, "LLM ERROR", e)
        state["ready"] = True
    if os.environ.get("WARM_UP") == "1":
        asyncio.get_running_loop().run_in_executor(None, run)


def app():
    a = web.Application(client_max_size=8 * 2 ** 20)
    a.on_startup.append(warm)
    a.add_routes([web.post("/reset", reset), web.post("/step", step), web.post("/stop", stop), web.get("/ready", ready), web.get("/tools", tools)])
    return a


if __name__ == "__main__":
    web.run_app(app(), port=int(os.environ.get("PORT", 9000)), print=None)
