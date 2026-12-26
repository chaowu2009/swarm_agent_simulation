"""Runs the lockstep loop: observe, let each agent act, move the world. The clock stops while a robot thinks."""
import asyncio
import math
import time
import numpy as np
from ilab_agents import console, fieldmap as fm
from .scenarios import Judge, ORDER, SCENARIOS
from .station import Station
from .world import DT, World

ROBOTS = ["ugv_a", "ugv_b", "ugv_c"]
MEMBERS = ["operator", *ROBOTS]


class LocalAgent:
    """An agent in this process. Used for scripted runs and tests."""

    def __init__(self, llm=None):
        self.llm, self.agent = llm, None

    async def reset(self, cfg):
        from ilab_agents.agent import Agent
        self.agent = Agent(cfg, self.llm)
        return self.agent.llm.model

    async def stop(self):
        if self.agent and hasattr(self.agent.llm, "cancel"):
            self.agent.llm.cancel()

    async def step(self, obs, may_think):
        if may_think:
            return await asyncio.to_thread(self.agent.step, obs, True)
        return self.agent.step(obs, False)


class RemoteAgent:
    """An agent in its own container, reached over HTTP. If the container stops, the robot is dead."""

    def __init__(self, url, session, think_timeout=900):
        self.url, self.session, self.think_timeout = url.rstrip("/"), session, think_timeout

    async def _post(self, path, body, timeout):
        import aiohttp
        try:
            async with self.session.post(self.url + path, json=body, timeout=aiohttp.ClientTimeout(total=timeout, connect=3)) as r:
                if r.status != 200:
                    raise ConnectionError(f"{self.url}: HTTP {r.status}")
                return await r.json()
        except (aiohttp.ClientError, asyncio.TimeoutError) as e:
            raise ConnectionError(f"{self.url}: {e}")

    async def reset(self, cfg):
        return (await self._post("/reset", cfg, 5))["model"]

    async def stop(self):
        try:
            await self._post("/stop", {}, 5)
        except ConnectionError:
            pass

    async def step(self, obs, may_think):
        return await self._post("/step", {"obs": obs, "may_think": may_think}, self.think_timeout if may_think else 10)


class Simulation:
    def __init__(self, agents, scenario="survey", seed=1, auto_approve=False, secret="demo", on_event=None, map="field"):
        self.agents, self.name, self.spec = agents, scenario, SCENARIOS[scenario]
        self.world, self.station = World(ROBOTS, seed, map), Station(MEMBERS, secret)
        self.station.auto, self.map = auto_approve, map
        self.secret, self.judge = secret, Judge(self)
        self.events, self.on_event = [], on_event
        self.status = {r: {} for r in ROBOTS}
        self.want, self.turn = {}, 0
        self.thinking, self.llm_error, self.model = None, None, ""
        self.boot, self.down, self.retry = 0, {}, {}
        self.fault_done, self.finished, self.quiet = False, None, 0.0
        self.calls, self.think_s, self.refused, self.peak_false = 0, 0.0, 0, 0.0
        self.led = ([], np.zeros(fm.N_CELLS, bool), np.zeros(fm.N_CELLS, bool))
        self._next_check = 0.0

    def cfg(self, rid):
        self.boot += 1
        return {"id": rid, "members": MEMBERS, "secret": self.secret, "boot": self.boot, "map": self.map}

    async def start(self):
        for r in ROBOTS:
            try:
                self.model = await self.agents[r].reset(self.cfg(r))
            except ConnectionError as e:
                self.fail(r, str(e))
        text = self.spec.get("order", ORDER)
        if text:
            self.order(text)

    def emit(self, e):
        self.events.append(e)
        if e["robot"] in ("world", "operator") or e["kind"] == "approval":     # robots print their own lines
            to = f"to {e['to']}: " if e.get("to") else ""
            console.line(e["robot"], e["t"], {"approval": "ASKS", "say": "SENDS"}.get(e["kind"], "FIELD"), to + e["text"])
        if self.on_event:
            self.on_event(e)

    def say(self, text, kind="world"):
        self.emit({"t": round(self.world.t, 1), "robot": "world", "kind": kind, "text": text})

    def order(self, text, to=None):
        to = self.station.order(text, to, self.world.t)
        self.finished, self.quiet = None, 0.0
        self.emit({"t": round(self.world.t, 1), "robot": "operator", "kind": "say", "to": to, "text": text})

    def fail(self, rid, why):
        if rid not in self.down:
            self.world.robots[rid].powered = False
            self.say(f"{rid}'s agent stopped responding, so the robot is dead in place")
        self.down[rid], self.retry[rid] = why, time.time() + 4
        self.want[rid] = False

    def inject(self, fault, rid):
        """Faults from the web page's buttons or a scenario."""
        r = self.world.robots[rid]
        if fault.startswith("trap_"):
            self.world.trap(rid, fault[5:])
            self.judge.on_trap(rid, fault[5:])
            self.say(f"Fault: {rid} is trapped ({fault[5:].replace('_', ' ')})")
        elif fault in ("freeze", "freeze_escort"):
            self.world.freeze(rid, fault == "freeze_escort")
            self.judge.on_freeze(rid)
            self.say(f"Fault: {rid}'s camera froze and keeps repeating one image")
        elif fault == "power_off":
            r.powered = False
            self.say(f"Fault: {rid} lost all power")
        elif fault == "repair":
            r.trap = r.frozen = None
            r.nav_needs_camera = r.radio_off = False
            if rid not in self.down:
                r.powered = True
            self.say(f"{rid} was repaired")

    def scripted_faults(self):
        w = self.world
        if "radio" in self.spec and w.radio_script is None:
            w.radio_script = {"stage": "armed", "fail": self.spec["radio"]["fail"]}
        if "fault" not in self.spec or self.fault_done:
            return
        for rid, s in self.status.items():
            full = 450 - int((fm.UNDER & (fm.CELL_SECTION == s.get("section"))).sum())      # a section with mountains is smaller
            if s.get("left") is not None and s["left"] <= full * (1 - self.spec["when"]["progress"]) and s["left"] > 60:
                kind, arg = self.spec["fault"]
                self.inject(f"trap_{arg}" if kind == "trap" else "freeze_escort" if arg else "freeze", rid)
                self.fault_done = True
                return

    async def tick(self):
        w = self.world
        news = w.tick()
        if news:
            self.say(news)
        self.scripted_faults()
        for rid in list(self.down):
            if time.time() > self.retry[rid]:
                try:
                    await self.agents[rid].reset(self.cfg(rid))
                    del self.down[rid]
                    w.robots[rid].powered = True
                    self.say(f"{rid}'s agent is back and rejoins with an empty memory")
                except ConnectionError:
                    self.retry[rid] = time.time() + 4
        # One robot thinks per tick, because they share one language model.
        order = ROBOTS[self.turn:] + ROBOTS[:self.turn]
        self.thinking = next((r for r in order if self.want.get(r) and w.robots[r].powered), None)
        if self.thinking:
            self.turn = (ROBOTS.index(self.thinking) + 1) % 3
        live = [r for r in ROBOTS if w.robots[r].powered]
        obs = {r: w.observe(r) for r in live}
        acts = await asyncio.gather(*(self.agents[r].step(obs[r], r == self.thinking) for r in live), return_exceptions=True)
        self.thinking = None
        for r, a in zip(live, acts):
            if isinstance(a, ConnectionError):
                self.fail(r, str(a))
                continue
            if isinstance(a, BaseException):
                raise a
            w.apply(r, a)
            w.transmit(r, a["outbox"])
            self.status[r], self.want[r] = a["status"], a["want_think"]
            for e in a["log"]:
                if e.get("seconds"):
                    self.calls += 1
                    self.think_s += e["seconds"]
                self.refused += e["kind"] == "refused"
                self.judge.note(e)
                self.emit(e)
        errors = [a["llm_error"] for a in acts if isinstance(a, dict) and a["llm_error"]]
        self.llm_error = errors[0] if errors else None
        for r in ROBOTS:
            if r not in live:
                w.collect(r)
        for e in self.station.step(w.t, w.collect("operator")):
            self.emit(e)
        w.transmit("operator", self.station.out)
        self.station.out = []
        if w.t >= self._next_check:
            self._next_check = w.t + 2
            self.led = self.station.ledger()
            self.peak_false = max(self.peak_false, self.false_credit())
            self.check_finished()

    def false_credit(self):
        return float((self.led[1] & ~self.world.seen).sum() * fm.CELL_AREA)

    def check_finished(self):
        """The run ends when the survey is covered and every robot is parked, stranded or gone."""
        m, w = self.station.mission, self.world
        settled = bool(m) and w.t > 20
        for rid, r in w.robots.items():
            s = self.status[rid]
            if not r.powered or r.radio_off:
                continue
            if s.get("open") or (not r.trap and r.x > 0) or (not r.trap and s.get("doing", "").startswith(("following", "leading"))):
                settled = False
        self.quiet = self.quiet + 2 if settled else 0.0
        if self.quiet >= 20 and not self.finished:
            self.finished = "The survey is covered and every robot is parked or waiting for recovery."
            self.say(self.finished, "done")

    def metrics(self):
        w, m = self.world, self.station.mission
        cells = fm.OBSERVABLE & np.isin(fm.CELL_SECTION, m["sections"] if m else fm.SECTIONS)
        by = np.sum([w.seen_by[r] for r in ROBOTS], axis=0)
        return {"time_s": round(w.t), "found": len(self.station.debris), "covered_pct": round(100 * float((self.led[1] & cells).sum() / cells.sum()), 1),
                "repeated_pct": round(100 * float(((by > 1) & cells).sum() / cells.sum()), 1),
                "false_credit_m2": round(self.false_credit()), "peak_false_credit_m2": round(self.peak_false),
                "distance_m": round(sum(r.odo for r in w.robots.values())), "llm_calls": self.calls, "refused": self.refused,
                "llm_seconds": round(self.think_s), "s_per_call": round(self.think_s / self.calls, 1) if self.calls else None,
                "contacts": sum(r.contacts for r in w.robots.values())}

    def snapshot(self):
        w = self.world
        return {"t": round(w.t, 1), "scenario": self.name, "title": self.spec["title"], "about": self.spec["about"], "model": self.model,
                "robots": [{"id": r.id, "x": round(r.x, 2), "y": round(r.y, 2), "th": round(r.th, 2), "battery": round(r.battery),
                            "powered": r.powered, "frozen": bool(r.frozen), "trapped": bool(r.trap), "radio_off": r.radio_off, "estop": r.estop,
                            "wants": bool(self.want.get(r.id)), **self.status[r.id]} for r in w.robots.values()],
                "map": {"id": self.map, **{k: fm.MAPS[self.map][k] for k in ("title", "mountains")}},
                "covered": fm.pack(self.led[1]), "support": fm.pack(self.led[2]), "ledger": self.led[0],
                "debris": [{"kind": d["kind"], "x": round(d["x"], 1), "y": round(d["y"], 1), "mass_g": d["mass_g"],
                            "found": any(math.hypot(d["x"] - f["x"], d["y"] - f["y"]) < 1.5 for f in self.station.debris)} for d in w.debris],
                "requests": [{"id": k, **q} for k, q in self.station.requests.items()], "auto": self.station.auto,
                "team": self.station.context(w.t), "metrics": self.metrics(), "checks": self.judge.checks(), "finished": self.finished, "thinking": self.thinking,
                "llm_error": self.llm_error}
