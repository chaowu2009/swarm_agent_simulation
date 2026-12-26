"""Scripted runs without the web page: python -m ugv_sim.run --scenario trapped_light --runs 3"""
import argparse
import asyncio
import json
import time
from ilab_agents import console, fieldmap as fm
from ilab_agents.llm import LLM
from .scenarios import SCENARIOS
from .sim import LocalAgent, ROBOTS, Simulation


async def one(name, seed, limit, verbose, record=None, llm=None, patience=0, map="field"):
    """One mission. patience: how many model errors in a row to wait out before giving up."""
    def show(e):
        if verbose and not console.ON and e["kind"] != "find":
            why = f"   [{e['reason']}] ({e['seconds']} s)" if e.get("reason") else ""
            to = f" -> {e['to']}" if e.get("to") else ""
            print(f"{e['t']:6.1f} {e['robot']:8} {e['kind']:8}{to} {e['text']}{why}", flush=True)
    sim = Simulation({r: LocalAgent(llm) for r in ROBOTS}, name, seed, auto_approve=True, on_event=show, map=map)
    await sim.start()
    began, last, errors, row = time.time(), -9, 0, 0
    while not sim.finished and sim.world.t < limit:
        await sim.tick()
        row = row + 1 if sim.llm_error else 0
        if sim.llm_error:
            errors += 1
            if row > patience:
                raise SystemExit("The language model is not available: " + sim.llm_error)
            await asyncio.sleep(4)
        if record is not None and sim.world.t - last >= 1:
            last = sim.world.t
            record.append(sim.snapshot())
    if record is not None:
        record.append(sim.snapshot())
    return {"scenario": name, "map": map, "seed": seed, "model": sim.model, "finished": bool(sim.finished), **sim.metrics(),
            "wall_s": round(time.time() - began), "model_errors": errors, "checks": sim.judge.checks()}, sim


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scenario", default="survey", help="a scenario name, or 'all'. Names: " + ", ".join(SCENARIOS))
    p.add_argument("--map", choices=fm.MAPS, default="field")
    p.add_argument("--runs", type=int, default=1)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--limit", type=float, default=1200, help="stop after this many simulated seconds")
    p.add_argument("--quiet", action="store_true")
    p.add_argument("--out", help="write results to this JSON file")
    p.add_argument("--record", help="write a replay of the last run to this JSON file")
    a = p.parse_args()
    names = [n for n in SCENARIOS if n != "free"] if a.scenario == "all" else [a.scenario]
    results = []
    for n in names:
        for k in range(a.runs):
            rec = [] if a.record else None
            res, sim = asyncio.run(one(n, a.seed + k, a.limit, not a.quiet, rec, LLM(), map=a.map))
            results.append(res)
            print(json.dumps({k: v for k, v in res.items() if k != "checks"}))
            for c in res["checks"]:
                print("   ", {True: "PASS", False: "MISS", None: "n/a"}[c["ok"]], c["check"], f"({c['detail']})" if c["detail"] else "")
            if a.record:
                json.dump({"frames": rec, "events": sim.events}, open(a.record, "w"))
    if a.out:
        json.dump(results, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
