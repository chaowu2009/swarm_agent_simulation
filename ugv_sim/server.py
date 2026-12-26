"""The world and the web page. Run with python -m ugv_sim.server and open http://localhost:8080"""
import asyncio
import json
import os
import pathlib
import time
import traceback
import aiohttp
from aiohttp import web
from ilab_agents import console, fieldmap as fm
from .scenarios import SCENARIOS
from .sim import LocalAgent, ROBOTS, RemoteAgent, Simulation
from .world import DT

WEB = pathlib.Path(__file__).parents[1] / "web"


class Hub:
    def __init__(self):
        self.sim, self.task, self.clients = None, None, set()
        self.speed, self.paused, self.error = 5.0, False, None
        self.session = None
        self.running, self.loading, self.busy = False, None, asyncio.Lock()

    def agents(self):
        urls = os.environ.get("AGENT_URLS")             # "ugv_a=http://ugv-a:9000,ugv_b=..."
        if not urls:
            return {r: LocalAgent() for r in ROBOTS}
        return {k: RemoteAgent(u, self.session) for k, u in (p.split("=", 1) for p in urls.split(","))}

    async def halt(self):
        """Stop the current run and drop any LLM call it is waiting for."""
        self.running = False
        if self.task:
            self.task.cancel()
            await asyncio.gather(self.task, return_exceptions=True)
            self.task = None
        if self.sim:
            self.sim.thinking = None
            await asyncio.gather(*(a.stop() for a in self.sim.agents.values()))

    async def start(self, name, run=True, map="field"):
        async with self.busy:
            await self.halt()
            auto = self.sim.station.auto if self.sim else False
            self.sim = Simulation(self.agents(), name, int(time.time()) % 10000, auto_approve=auto,
                                  secret=os.environ.get("TEAM_SECRET", "demo"), on_event=lambda e: self.push({"event": e}), map=map)
            self.paused, self.error, self.running = False, None, run
            self.push({"reset": True})
            if run:
                self.task = asyncio.create_task(self.loop())

    async def end(self):
        async with self.busy:
            if self.running:
                await self.halt()
                self.sim.say("Run ended by the operator")

    async def warm_up(self):
        """Watch the robot container that loads the model, so the page can say when it is ready."""
        url = next((a.url for a in self.agents().values() if isinstance(a, RemoteAgent)), None)
        while url:
            try:
                async with self.session.get(url + "/ready", timeout=aiohttp.ClientTimeout(total=3)) as r:
                    d = await r.json()
                self.loading = None if d["ready"] else d["model"]
                if d["ready"]:
                    return
            except (aiohttp.ClientError, asyncio.TimeoutError):
                self.loading = self.loading or "the model"
            await asyncio.sleep(1)

    async def loop(self):
        try:
            await self.sim.start()
            while True:
                began = time.monotonic()
                if self.paused:
                    await asyncio.sleep(0.1)
                    continue
                await self.sim.tick()
                if self.sim.finished:
                    self.running = False
                    return
                if self.sim.llm_error:                  # the clock waits for the language model
                    await asyncio.sleep(4)
                await asyncio.sleep(max(0, DT / self.speed - (time.monotonic() - began)))
        except asyncio.CancelledError:
            raise
        except Exception as e:
            traceback.print_exc()
            self.running = False
            self.error = f"The simulation stopped: {type(e).__name__}: {e}"

    def push(self, obj):
        text = json.dumps(obj)
        for q in self.clients:
            q.put_nowait(text)

    def state(self):
        return {"state": {**self.sim.snapshot(), "speed": self.speed, "paused": self.paused, "error": self.error,
                          "running": self.running, "loading": self.loading}}


hub = Hub()


async def ws(req):
    sock = web.WebSocketResponse(heartbeat=30)
    await sock.prepare(req)
    q = asyncio.Queue()
    await sock.send_json({"scenarios": {k: v["title"] for k, v in SCENARIOS.items()},
                          "maps": {k: {"title": v["title"], "mountains": v["mountains"]} for k, v in fm.MAPS.items()}})
    for e in list(hub.sim.events):
        await sock.send_json({"event": e})
    hub.clients.add(q)

    async def pump():
        while True:
            await sock.send_str(await q.get())
    p = asyncio.create_task(pump())
    try:
        async for m in sock:
            if m.type != aiohttp.WSMsgType.TEXT:
                continue
            try:
                await command(json.loads(m.data))
            except (KeyError, ValueError, TypeError):
                pass                                    # ignore malformed commands from a page
    finally:
        hub.clients.discard(q)
        p.cancel()
    return sock


async def command(c):
    sim, do = hub.sim, c["do"]
    if do == "start" and c["scenario"] in SCENARIOS:
        if not hub.running and not hub.loading:
            await hub.start(c["scenario"], map=c["map"] if c.get("map") in fm.MAPS else "field")
    elif do == "end":
        await hub.end()
    elif do == "auto":
        sim.station.auto = bool(c["on"])
    elif do == "speed":
        hub.speed = min(50.0, max(0.5, float(c["x"])))
    elif not hub.running:
        return                                          # the rest only makes sense during a run
    elif do == "order" and str(c["text"]).strip():
        sim.order(str(c["text"])[:500], c.get("to") if c.get("to") in ROBOTS else None)
    elif do == "approve":
        q = sim.station.answer(c["request"], bool(c["yes"]))
        if q:
            sim.emit({"t": round(sim.world.t, 1), "robot": "operator", "kind": "say", "to": q["robot"],
                      "text": "Arm use approved." if c["yes"] else "Arm use refused."})
    elif do == "fault" and c["robot"] in ROBOTS:
        sim.inject(str(c["fault"]), c["robot"])
    elif do == "estop":
        on = not all(r.estop for r in sim.world.robots.values())
        for r in sim.world.robots.values():
            r.estop = on
        sim.say("Emergency stop: all robots halted" if on else "Emergency stop released")
    elif do == "pause":
        hub.paused = not hub.paused


async def beat(app):
    async def run():
        while True:
            await asyncio.sleep(0.2)
            if hub.clients:
                try:
                    hub.push(hub.state())
                except Exception:
                    traceback.print_exc()

    async def clock():
        who, since, told = None, 0, 0
        while True:
            await asyncio.sleep(1)
            s, now = hub.sim, time.monotonic()
            if s.thinking != who:
                who, since, told = s.thinking, now, now
            elif who and now - told >= 10:
                told = now
                console.line("world", s.world.t, "CLOCK", f"stopped while {who} thinks, {now - since:.0f} s so far")
    hub.session = aiohttp.ClientSession()
    hub.loading = "the model" if os.environ.get("AGENT_URLS") else None
    await hub.start(os.environ.get("SCENARIO", "survey"), run=False)
    jobs = [asyncio.create_task(hub.warm_up()), asyncio.create_task(run()), asyncio.create_task(clock())]
    yield
    for j in jobs:
        j.cancel()
    await hub.halt()
    await hub.session.close()


def app():
    a = web.Application()
    a.cleanup_ctx.append(beat)

    async def index(_):
        return web.FileResponse(WEB / "index.html")
    a.add_routes([web.get("/", index), web.get("/ws", ws)])
    return a


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8080))
    print(f"Open http://localhost:{port}", flush=True)
    web.run_app(app(), port=port, print=None)
