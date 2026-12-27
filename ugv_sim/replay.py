"""Adds recorded runs to replay.html: python -m ugv_sim.replay results/recording.json

Make a recording with python -m ugv_sim.run --record. The page is rebuilt from web/index.html, and runs that
are already in replay.html stay. A run of the same scenario on the same map is replaced.
"""
import argparse
import json
import pathlib

ROOT = pathlib.Path(__file__).parents[1]
START, END = "<script>window.REPLAY=", "</script>"


def read(page):
    """The runs inside a replay page."""
    if START not in page:
        return {}
    return json.loads(page.split(START, 1)[1].split(END, 1)[0].rstrip("; \n"))["runs"]


def add(runs, recording):
    last = recording["frames"][-1]
    where = last.get("map", {}).get("id", "field")
    key = last["scenario"] + ("" if where == "field" else "-" + where)
    runs[key] = {"title": last["title"], "map": where, "frames": recording["frames"], "events": recording["events"]}
    return key


def build(runs):
    page = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    data = json.dumps({"runs": runs}, separators=(",", ":")).replace("</", "<\\/")
    return page.replace("<script>\n", f"{START}{data}{END}\n<script>\n", 1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("recordings", nargs="*")
    p.add_argument("--page", type=pathlib.Path, default=ROOT / "replay.html")
    a = p.parse_args()
    runs = read(a.page.read_text(encoding="utf-8")) if a.page.exists() else {}
    for f in a.recordings:
        print("added", add(runs, json.loads(pathlib.Path(f).read_text(encoding="utf-8"))))
    a.page.write_text(build(runs), encoding="utf-8")
    print(f"{a.page} has {len(runs)} runs: {', '.join(runs)}")


if __name__ == "__main__":
    main()
