"""The offline replay page."""
from ugv_sim import replay


def recording(scenario, map=None):
    frame = {"scenario": scenario, "title": "A </script> title", **({"map": {"id": map}} if map else {})}
    return {"frames": [frame], "events": []}


def test_runs_on_both_maps_are_kept_apart_and_survive_a_rebuild():
    runs = {}
    replay.add(runs, recording("survey"))
    replay.add(runs, recording("survey", "mountains"))
    replay.add(runs, recording("survey", "mountains"))
    assert {k: r["map"] for k, r in runs.items()} == {"survey": "field", "survey-mountains": "mountains"}
    assert replay.read(replay.build(replay.read(replay.build(runs)))) == runs
