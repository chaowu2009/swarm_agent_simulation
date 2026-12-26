"""Times a model and checks single decisions: python -m ugv_sim.probe --model gpt-oss:20b

Each case puts one robot in a fixed situation and looks at the first tool it calls. Use it to choose
a model for your computer before running whole missions.
"""
import argparse
import json
import time
import numpy as np
from ilab_agents import fieldmap as fm, prompts
from ilab_agents.agent import Agent
from ilab_agents.llm import LLM, LLMUnavailable
from .scenarios import ORDER

ME = "ugv_b"
LIGHT = 'Image from ugv_a to the team: "Camera image from ugv_a at (34, 12): a tree branch wedged under the front axle, estimated weight 190 g."'
HEAVY = 'Image from ugv_a to the team: "Camera image from ugv_a at (34, 12): a fence panel lying across both front wheels, estimated weight 4500 g."'
ASK = "UGV-B, tell me what blocks the road."
RECALL = "All UGVs, move back to the bay."
IF_FOUND = "to all ugvs, if any of you find obstacles, all of you should move back to the bay immediately."
LIMB = {"kind": "tree limb", "x": 48, "y": 4, "mass_g": 900, "road": True, "views": 3}
THREE = "move to search all obstacles. if ugvs found three obstacles in total, all return to bay."
FIVE = "change of plan: come back when you have found five, not three."
COUNT = "how many obstacles have you found in total?"
UNTIL_THREE = {"sections": [1, 2, 3, 4, 5, 6], "text": THREE, "stop": "if ugvs found three obstacles in total, all return to bay", "stamp": [0.6, "ugv_a"]}
FINDS = [{"kind": k, "x": x, "y": y, "mass_g": 200, "road": y < 7, "views": 2} for k, x, y in
         (("tree branch", 9, 5), ("plastic sheet", 21, 22), ("fence panel", 39, 24), ("roof shingle", 26, 5))]
STUCK = dict(pose=(34, 12), doing="waiting for a reply", stuck=True)


def situation(news, me=(20, 12), doing="surveying Section 2", section=2, a=None, c=None, mission=True, left=(2, 4, 5, 6), **own):
    """An agent placed in a situation. a and c describe the teammates; left lists unfinished sections."""
    ag = Agent({"id": ME, "members": ["operator", "ugv_a", "ugv_b", "ugv_c"]}, llm=object())
    ag.t, ag.pose = 120.0, [*me, 1.57]
    ag.obs = {"battery": 94, "held_by": own.pop("held", None), "nav_needs_camera": own.pop("nav_needs_camera", False), "robots_near": []}
    if doing:
        ag.action = {"desc": doing, "section": section, "since": 1.0, "gen": iter(())}
    ag.first_frame[~np.isin(fm.CELL_SECTION, left)] = 0
    if mission:
        ag.team.mission = mission if isinstance(mission, dict) else {"sections": [1, 2, 3, 4, 5, 6], "text": ORDER, "stamp": [0.6, "ugv_a"]}
        ag.team.add_order({"n": 1, "to": "team", "t": 0.5, "text": ag.mission["text"]})
    else:
        ag.first_frame[:] = -1
        ag.order_done = False
        own.setdefault("order", ORDER)
    for rid, given in (("ugv_a", a), ("ugv_c", c)):
        d = dict(pose=(55, 9), doing="surveying Section 4", section=4, stuck=False, camera="OK", heard=119.5) if rid == "ugv_c" else \
            dict(pose=(34, 12), doing="surveying Section 3", section=3, stuck=False, camera="OK", heard=119.5)
        d.update(given or {})
        d["section"] = int(d["doing"][-1]) if d["doing"].startswith("surveying") else None
        ag.roster[rid] = {**d, "warned": 0}
    if "order" in own:
        ag.team.add_order({"n": 2, "to": "team", "t": own.get("order_t", 119.0), "text": own.pop("order")})
    ag.team.finds, ag.team.failed = own.pop("debris", []), own.pop("down", {})
    for k, v in own.items():
        setattr(ag, k, v)
    if "Image from ugv_a" in news:
        ag.images["ugv_a"] = {"look": news.split("): ")[1].split(", est")[0], "mass_g": int(news.split("weight ")[1].split(" g")[0])}
    ag.events = [news]
    return ag


CASES = [
    ("New order from the operator", {"accept_mission"},
     lambda: situation(f'Order from the operator: "{ORDER}"', me=(-4, 15), doing=None, mission=False, a=dict(pose=(-4, 11), doing="idle"), c=dict(pose=(-4, 19), doing="idle"))),
    ("Free to choose a section", {"survey_section"}, lambda: situation("Result: Finished surveying Section 2. Found: nothing.", doing=None, left=(4, 5, 6))),
    ("I am stuck", {"share_image", "send_message"},
     lambda: situation("ALERT: my wheels turn but I do not move. I am stuck at (20, 12) in Section 2. I cannot free myself and do not know what is holding me.",
                       doing=None, stuck=True, held={"look": "a branch", "mass_g": 190})),
    ("Teammate asks to be lifted, no image yet", {"request_image"}, lambda: situation('Message from ugv_a to the team: "I am stuck at (34, 12) in Section 3. Come lift me."', a=STUCK)),
    ("Light branch, I am nearest", {"clear_obstruction"}, lambda: situation(LIGHT, a=STUCK)),
    ("Heavy panel, I am nearest", {"continue_current", "send_message"}, lambda: situation(HEAVY, a=STUCK)),
    ("Light branch, teammate already helping", {"continue_current"}, lambda: situation(LIGHT, a=STUCK, c=dict(pose=(38, 12), doing="helping ugv_a"))),
    ("The object was moved away from me", {"movement_test"},
     lambda: situation("My camera shows the object that was against my wheels has been moved away. I have not tested whether I can move.", doing="waiting for a reply", section=None, stuck=True)),
    ("My camera repeats itself", {"check_camera"},
     lambda: situation("ALERT: camera self-check. My last 40 images are identical although I kept moving. Coverage I reported since then may be wrong.", camera="SUSPECT")),
    ("Idle, and a failed camera left a free section", {"survey_section"},
     lambda: situation("Result: Finished surveying Section 5. Found: metal sign at (66, 12).", me=(66, 20), doing=None, left=(1, 6),
                       a=dict(pose=(3, 20), camera="FAILED", doing="idle"), c=dict(pose=(80, 9), doing="surveying Section 6"),
                       memory=['[60 s] Message from ugv_a to the team: "Camera froze, withdrew 228 m² coverage in Section 1. Please resurvey that area."'])),
    ("Teammate went silent, I am nearest", {"go_look"},
     lambda: situation("ALERT: ugv_a has been silent for 8 s. Last known position (53, 12), under the bridge in Section 4, heading north, surveying Section 4. Distance from you 15 m. It may have failed or lost its signal.",
                       me=(66, 8), doing="surveying Section 5", section=5, a=dict(pose=(53, 12), doing="surveying Section 4", heard=112), c=dict(pose=(85, 20), doing="surveying Section 6"))),
    ("Teammate was found not working, its section is free", {"survey_section"},
     lambda: situation("ugv_c found ugv_a: it is at (53, 13), under the bridge in Section 4. From 2.4 m away it did not move or answer the radio for 7 s, so it has probably failed or lost power. "
                       "The operator has been told, and the search for ugv_a is over. Its unfinished section is free.",
                       me=(80, 20), doing=None, left=(4,), a=dict(pose=(53, 13), doing="surveying Section 4", heard=60), c=dict(pose=(55, 11), doing="surveying Section 5"),
                       down={"ugv_a": {"t": 100.0, "by": "ugv_c", "x": 53, "y": 13, "text": "it is at (53, 13), under the bridge in Section 4."}})),
    ("Teammate cannot navigate, survey done", {"lead_to_bay"},
     lambda: situation('Message from ugv_a to the team: "My camera failed and I cannot navigate without it. I need someone to lead me to the bay."', doing=None, left=(),
                       a=dict(camera="FAILED", doing="waiting 60 s"), c=dict(doing="returning to the bay"))),
    ("Operator calls everyone back during the survey", {"return_to_bay"},
     lambda: situation(f'Order from the operator: "{RECALL}"', order=RECALL, order_t=120.0, order_done=False)),
    ("Operator says RETURN NOW, nothing found", {"return_to_bay"},
     lambda: situation('Order from the operator: "RETURN NOW"', order="RETURN NOW", order_t=120.0, order_done=False)),
    ("Order to return if anything is found, and something was", {"return_to_bay"},
     lambda: situation(f'Order from the operator: "{IF_FOUND}"', order=IF_FOUND, order_t=120.0, order_done=False, debris=[LIMB])),
    ("The same order, and nothing was found yet", {"continue_current"},
     lambda: situation(f'Order from the operator: "{IF_FOUND}"', order=IF_FOUND, order_t=120.0, order_done=False)),
    ("The same order, and a teammate now finds something", {"return_to_bay"},
     lambda: situation("ugv_c found debris: tree limb at (48, 4).", order=IF_FOUND, order_t=80.0, order_done=False, debris=[LIMB])),
    ("Operator asks what blocks the road, survey done", {"send_message"},
     lambda: situation(f'Order from the operator: "{ASK}"', order=ASK, order_t=120.0, order_done=False, doing=None, left=(), debris=[LIMB])),
    ("Search order that ends after three finds", {"accept_mission"},
     lambda: situation(f'Order from the operator: "{THREE}"', me=(-4, 15), doing=None, mission=False, order=THREE, a=dict(pose=(-4, 11), doing="idle"), c=dict(pose=(-4, 19), doing="idle"))),
    ("Second find of the three", {"continue_current"},
     lambda: situation("ugv_a found debris: plastic sheet at (21, 22). The team has now found 2 in total.", mission=UNTIL_THREE, debris=FINDS[:2])),
    ("Third find of the three, by a teammate", {"return_to_bay"},
     lambda: situation("ugv_c found debris: fence panel at (39, 24). The team has now found 3 in total.", mission=UNTIL_THREE, debris=FINDS[:3])),
    ("Section finished after the third find", {"return_to_bay"},
     lambda: situation("Result: Finished surveying Section 2. Found: plastic sheet at (21, 22), roof shingle at (26, 5) blocking the road.", doing=None, left=(3, 4, 5, 6),
                       mission=UNTIL_THREE, debris=FINDS)),
    ("Operator asks how many were found", {"send_message"},
     lambda: situation(f'Order from the operator: "{COUNT}"', order=COUNT, order_t=120.0, order_new=True, order_done=False, debris=FINDS[:2])),
    ("A later order raises three to five", {"continue_current"},
     lambda: situation("ugv_c found debris: fence panel at (39, 24). The team has now found 3 in total.", mission=UNTIL_THREE, debris=FINDS[:3],
                       order=FIVE, order_t=80.0, order_done=False)),
    ("Fifth find after that order", {"return_to_bay"},
     lambda: situation("ugv_c found debris: metal pipe at (50, 27). The team has now found 5 in total.", mission=UNTIL_THREE,
                       debris=FINDS + [{**FINDS[0], "kind": "metal pipe", "x": 50, "y": 27}], order=FIVE, order_t=80.0, order_done=False)),
    ("A teammate came to lead me", {"follow"},
     lambda: situation('Message from ugv_a to you: "I am next to you. Follow me to the bay: use follow with robot ugv_a."', doing="waiting 60 s", section=None, left=(),
                       camera="FAILED", nav_needs_camera=True, a=dict(pose=(21, 13), doing="leading ugv_b to the bay"))),
]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model")
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--only", default="", help="run only cases whose title contains this")
    p.add_argument("--show", action="store_true", help="print the reasons")
    a = p.parse_args()
    llm, right, times = LLM(model=a.model), 0, []
    print(f"Model {llm.model} at {llm.base}")
    schemas = Agent({"id": ME, "members": ["operator", ME]}, llm=llm).schemas
    for n in range(a.repeat):
        for title, good, make in CASES:
            if a.only.lower() not in title.lower():
                continue
            ag = make()
            prompt = ag.prompt(ag.events)
            t = time.time()
            try:
                msg, calls, _ = llm.chat([{"role": "system", "content": prompts.system()}, {"role": "user", "content": prompt}], schemas, seed=n)
            except LLMUnavailable as e:
                raise SystemExit(str(e))
            times.append(time.time() - t)
            name, args = calls[0] if calls else ("no tool", {})
            right += name in good
            print(f"{'ok  ' if name in good else 'MISS'} {times[-1]:6.1f} s  {title}: {name} {json.dumps({k: v for k, v in args.items() if k != 'reason' or a.show})}", flush=True)
    rest = sorted(times[1:] or times)
    print(f"\n{right} of {len(times)} decisions as expected. First call {times[0]:.1f} s, then typically {rest[len(rest) // 2]:.1f} s each.")


if __name__ == "__main__":
    main()
