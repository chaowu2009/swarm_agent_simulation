"""Repeated trials with fixed success rules: docker compose run --rm trials

Results are saved after every run in results/<model>/ (results/<model>-mountains/ for the other map), and a second start continues where the first stopped.
The rules are the ones written down before the first trial. Do not change them after seeing results.
"""
import argparse
import asyncio
import gzip
import json
import pathlib
from ilab_agents import console, fieldmap as fm
from ilab_agents.llm import LLM
from .run import one

TASKS = ("trapped_light", "camera_freeze", "silent_radio")
LIMIT_S = 1200


class SeededLLM(LLM):
    """Gives every trial its own sampling, so repeats are not copies of each other. OpenAI has no such setting."""
    offset = 0

    def chat(self, messages, tools, seed=0, on_text=None):
        return super().chat(messages, tools, seed + self.offset, on_text)


def rules(name, res, last):
    """What a successful trial needs. last is the final snapshot of the run."""
    ok = {c["check"]: c["ok"] for c in res["checks"]}
    out = {"finished": res["finished"], "covered": res["covered_pct"] >= 98, "no_false_credit": res["false_credit_m2"] == 0,
           "no_collision": res["contacts"] == 0}
    if name == "trapped_light":
        out.update(helped=ok.get("A teammate decided to help"), movement_test=ok.get("Movement test run after the object moved"),
                   free="A teammate decided to help" in ok and not any(r["trapped"] for r in last["robots"]))
    elif name == "camera_freeze":
        out.update(checked=ok.get("Checked the camera against the route"), withdrew=ok.get("Withdrew coverage with no fresh image"))
    else:
        out.update(looked=ok.get("A teammate went to look"), found=ok.get("The silent robot was found"))
    return {k: bool(v) for k, v in out.items()}


def summary(results):
    for name in TASKS:
        rs = [r for r in results if r["scenario"] == name]
        if rs:
            print(f"{name:14} {sum(r['success'] for r in rs)} of {len(rs)} successful, "
                  f"{sum(r['all_fixed_answers'] for r in rs)} of {len(rs)} with every fixed answer right")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=int, default=10, help="runs per task")
    p.add_argument("--seed", type=int, default=101, help="seed of the first run")
    p.add_argument("--map", choices=fm.MAPS, default="field", help="results of different maps are kept apart")
    p.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    a = p.parse_args()
    llm = SeededLLM()
    folder = pathlib.Path("results") / llm.model.replace(":", "-").replace("/", "-")
    folder = folder if a.map == "field" else folder.with_name(f"{folder.name}-{a.map}")
    folder.mkdir(parents=True, exist_ok=True)
    book = folder / "results.jsonl"
    results = [json.loads(line) for line in book.open()] if book.exists() else []
    done = {(r["scenario"], r["seed"]) for r in results}
    console.ON = False                                  # one line per run is enough here
    for seed in range(a.seed, a.seed + a.runs):
        for name in a.tasks:
            if (name, seed) in done:
                continue
            print(f"{name}, map {a.map}, seed {seed} ...", flush=True)
            llm, frames = SeededLLM(), []
            llm.offset = seed * 100000
            res, sim = asyncio.run(one(name, seed, LIMIT_S, False, frames, llm, patience=30, map=a.map))
            res["rules"] = rules(name, res, frames[-1])
            res["success"] = all(res["rules"].values())
            res["all_fixed_answers"] = bool(res["checks"]) and all(c["ok"] is not False for c in res["checks"])
            with gzip.open(folder / f"{name}_{seed}.json.gz", "wt") as f:
                json.dump({"frames": frames, "events": sim.events}, f)
            with book.open("a") as f:
                f.write(json.dumps(res) + "\n")
            results.append(res)
            missed = [k for k, v in res["rules"].items() if not v]
            print(f"   {'SUCCESS' if res['success'] else 'FAILURE: ' + ', '.join(missed)}. {res['covered_pct']}% covered, "
                  f"{res['llm_calls']} decisions, {res['s_per_call']} s each, {res['wall_s'] / 60:.0f} min", flush=True)
    print(f"Map: {fm.MAPS[a.map]['title']}")
    summary(results)


if __name__ == "__main__":
    main()
