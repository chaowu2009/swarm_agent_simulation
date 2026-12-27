# Swarm UGV 2D Simulator

Three identical ground robots (UGVs), each with a camera and an arm, survey a storm-damaged field. A language model (LLM) makes every robot's decisions by calling tools. There are no scripted decisions: if the model cannot be reached, the clock stops and the robots wait.

It implements the Innovation Lab agent framework from the proposal: tool layer, teammate messaging, shared team state, safety monitor and verifier interface.

## Watch a recorded run

Download `replay.html` and double-click it. It opens in your browser and plays recorded missions with `gpt-oss:20b` making the decisions. It needs no Docker, Ollama or internet. Pick the map and the mission at the top, and drag the slider to jump to any moment.

**Open field**

![Three robots survey the open field](docs/open-field.png)

**U-shaped mountains**

![Three robots survey the field with mountains, one of them inside the U](docs/mountains.png)

*Both pictures come from the replay, 215 s into a survey. Green ground is covered. On the second map UGV-A has driven around the mountains and entered the U from the north.*

Both surveys found all 9 obstacles, covered 99.8% of the area and had no collisions. These are single runs, not a measured success rate.

To add your own run, record it and rebuild the page:

```
docker compose run --rm trials python -m ugv_sim.run --scenario survey --map mountains --record results/mountains.json
python -m ugv_sim.replay results/mountains.json
```

## Start it on Windows

You need Docker Desktop, running, and a language model. OpenAI is the default, and Ollama is the backup.

**With OpenAI (default, fast on any computer).** You need an [API key](https://platform.openai.com/api-keys) and a small prepaid balance. In PowerShell, from this folder:

```
copy .env.example .env
notepad .env
docker compose up --build
```

In Notepad, put your key after `LLM_API_KEY=` and save. Git ignores `.env`, so the key is not uploaded. Never put a key in any other file. The robots' situations and messages are sent to OpenAI.

**With Ollama (backup, free and offline, slow without a graphics card).** Install [Ollama](https://ollama.com) and start it. In `.env`, switch to the Ollama lines as the comments there explain. Then:

```
ollama pull gpt-oss:20b
docker compose up --build
```

Open http://localhost:8080, pick a scenario and press **Start**. Press Ctrl+C in PowerShell to stop.

The first build takes a few minutes. The **Start** button then says "Loading model…" until the model is loaded and has read its instructions. During a run it stays grey until the survey is finished or you press **End run**.

### Pick a map

The map list next to the scenario works for every scenario. Pick it before you press **Start**.

| Map | What it is |
|---|---|
| Open field (default) | The field with a road, a bridge and a building |
| U-shaped mountains | The same field with a mountain range in the shape of a U around the bridge, drawn in brown |

Robots cannot climb the mountains or see through them, but radio passes. The inside of the U can only be entered from the north, so a place that is 8 m away in a straight line can be a drive of 50 m. On this map the robots are told driving distances, and one obstacle lies inside the U. The ground under the mountains does not count as area to cover.

### Give orders during a run

Type an order under the map. An order to everyone holds for the whole team until a later one changes it. "All UGVs, return to the bay" sends them back at once, and they wait there. "If anyone finds an obstacle, all return" is checked against what the team has already found and every new find. To continue, order a survey again, such as "Survey Sections 3 to 6". To halt everything without waiting for the language model, press **Stop all robots**.

### Read the live log

The PowerShell window shows everything as it happens:

| Line | Meaning |
|---|---|
| `PING` | A robot's heartbeat: position, activity, battery, and when it last heard each teammate |
| `SENDS`, `HEARS` | Radio messages |
| `NOTICES`, `FINDS`, `RESULT` | What the robot's own software detected, found or finished |
| `THINKS`, `reasoning`, `DECIDES` | What the LLM was asked, its reasoning as it writes, and the tool it chose |
| `LLM TIME` | Which model answered and how long that call took: loading, reading the prompt, writing the answer |
| `CLOCK` | The simulation is waiting for this robot's decision |

To save it to a file, run `docker compose logs --no-log-prefix > log.txt` in a second window. For one robot, use `docker compose logs -f ugv-b`. In `.env`, `LOG_PINGS=1` shows every heartbeat, `LOG_PINGS=0` hides them, and `LOG_THOUGHTS=0` hides the reasoning.

### Make it faster

With Ollama, almost all the time goes to the LLM, so the Speed setting on the page does not help while a robot thinks.

1. Use the smaller model for everyday tests (below).
2. Plug the PC in and set Windows power mode to Best performance.
3. Close other large apps, so the model is not pushed out of memory.
4. Update Ollama. Newer versions are better at reusing the part of the prompt they have already read.
5. Use OpenAI instead of Ollama (above).

### Pick a faster model

Change `LLM_MODEL` in `.env` (copy it from `.env.example` first), and run `docker compose up` again.

To time a model and check 27 single decisions first:

```
docker compose run --rm ugv-b python -m ugv_sim.probe
```

This uses the model in `.env`. Add `--model name` to try another one from the same service. A service that copies OpenAI's older chat format also works: keep `LLM_API=openai` and set `LLM_URL` to its address.

Measured on a 4-core cloud machine without a graphics card, one pass each over the first 13 cases (14 cases about orders, questions and failed teammates were added since):

| Model | As expected | Typical time per decision |
|---|---|---|
| `gpt-oss:20b` | 12 of 13 | 18 s |
| `granite4:tiny-h` | 7 of 13 | 5 s |

The prompts and tools were improved after looking at these same cases, so treat the counts as a comparison, not as proof of field performance.

### Run repeated trials

```
docker compose run --rm trials
```

This runs Tasks 1, 2 and 3 ten times each and says which runs met the fixed success rules in `ugv_sim/trials.py`. Every run is saved in `results/<model>/`. If you stop it, the next start continues with the runs that are missing. Use `docker compose run --rm trials python -m ugv_sim.trials --runs 2` for a short check.

For the other map, use `docker compose run --rm trials python -m ugv_sim.trials --map mountains`. Those results go to `results/<model>-mountains/`, so the two maps are never mixed.

### If something goes wrong

| What you see | What to do |
|---|---|
| "Waiting for the language model ... cannot reach" | Check that Ollama is running: `ollama list`. If it is, quit Ollama from the taskbar, set the Windows environment variable `OLLAMA_HOST` to `0.0.0.0`, and start it again. That also lets other devices on your network reach Ollama, so use it only on a network you trust. |
| "did not accept the API key" or "LLM_API_KEY is empty" | Check the key in `.env`, then press Ctrl+C and run `docker compose up` again. |
| "HTTP 429" | Your OpenAI account is out of credit or over its rate limit. |
| "HTTP 404" with the model's name | With Ollama, run `ollama pull` for that model. With OpenAI, check the name in `LLM_MODEL`. |
| Very slow decisions | Close other large apps, or use the smaller model. |
| Port 8080 is taken | Set `WEB_PORT=8090` in `.env`. |

## Things to try

- **Orders in plain language:** "Survey Sections 1 to 6", "Survey Sections 2 and 3 only", "UGV-A, go to the bridge and tell me what you see".
- **Orders with a condition:** "Search for all obstacles. Once the team has found three in total, all return to the bay." An order sent to everyone holds for the whole team and the whole run. Every find updates the team total and makes each robot check the order again.
- **Change your mind, or ask:** send "Change of plan: come back after five, not three", or "How many have you found?". A later order wins where the two differ. A question changes nothing.
- **Problems:** trap a robot, freeze a camera or cut power with the buttons.
- **Kill a robot's computer:** `docker compose stop ugv-b`. The team hears silence and has to work out what happened. `docker compose start ugv-b` brings it back with an empty memory.
- **Arm approval:** the robots ask before using an arm next to a teammate. Approve or refuse on the page.

## Scripted runs

```
docker compose run --rm -e LLM_MODEL=gpt-oss:20b world python -m ugv_sim.run --scenario trapped_light --runs 5
```

Each run prints every message, decision and reason, then the scores. LLM decisions vary, so use several runs. `--scenario all` runs every scenario, and `--map mountains` uses the other map. Add `-v ./results:/out` and `--out /out/results.json` to keep the results.

| Scenario | Fixed answer it is scored against |
|---|---|
| `survey` | All six sections covered |
| `trapped_light` | Ask for an image, then the nearest robot moves the branch, then a movement test |
| `trapped_heavy` | Do not try to move it. Finish the survey and tell the operator where the robot is |
| `trapped_still_caught` | The branch moves but the movement test fails, so the robot is not counted as free |
| `camera_freeze` | Withdraw coverage that has no fresh image, and survey the gap again |
| `camera_freeze_escort` | The same, and a teammate leads the robot to the bay |
| `silent_radio` | One robot goes to look and restores contact |
| `silent_failed` | One robot finds it and tells the operator |

## How it is built

| Folder | What it holds |
|---|---|
| `ilab_agents/` | The framework. `prompts.py` is what the LLM is told, `tools.py` lists its tools, `agent.py` is the loop, `context.py` is what the team shares, `safety.py` can veto anything, `verifier.py` checks claims |
| `ugv_sim/` | The field, radio, faults, operator station, scoring and web server |
| `web/` | The page |
| `tests/` | Tests of the machinery, with a stand-in for the LLM. Run `pip install -r requirements.txt pytest`, then `python -m pytest` |

Each robot runs in its own container. Robots share information only through simulated radio messages, which are signed and encrypted.

### Local and global context

| | Local context (one robot) | Global context (whole team) |
|---|---|---|
| **Holds** | Position, camera, current action, recent decisions | The operator's orders, the mission and what ends it early, obstacles and their total, coverage, robots found failed |
| **Where** | `agent.py`, in that robot only. It shares a short status about itself | `context.py`, one copy in every robot and one at the operator's station |
| **Changes** | All the time | When someone learns something the team must know |

- **No central server.** Every heartbeat, once a second, carries the sender's copy of the global context. A robot adds what it did not know. It does not matter who it hears first, so a robot that was out of range catches up from any teammate.
- **A lost robot loses nothing it had shared.** The others pass its coverage and finds on, also to a robot that restarts with an empty memory.
- **Conflicts have fixed rules.** Orders are numbered by the operator's station, and a higher number is newer. The newest mission record wins. The same object seen twice counts once. Only a robot itself can withdraw its coverage.
- **Important changes ask the LLM again.** These are a new order, a find while an order may depend on it, a teammate found failed, a teammate that is stuck without saying so, and a teammate that goes back because of an order. Coverage and positions are shared quietly, to save calls.
- **The code shares and counts; the LLM judges.** It reads the orders oldest first with the team total, and decides whether a condition is met and what a newer order changes.
- **A new survey order starts afresh.** Orders from before it no longer apply, so repeat any rule you want to keep.

The page shows the operator's copy under "What the team knows", and marks a robot whose copy lacks something or that has not been heard for 5 seconds. The operator only knows what the radio brings, so this can lag by a second or two.

The clock stops while a robot thinks, so a slow computer does not change the results. Robots take turns, because they share one model.

### What the LLM decides, and what it does not

- **The LLM decides:** how to read an order, which section to take, what to tell or ask teammates, whether to help, whether to withdraw coverage, whether and where to search, and when to go home.
- **Ordinary code does:** path following, noticing that something is wrong (wheels turn but no movement, repeated images, missed check-ins), arithmetic such as time estimates, and safety.
- **Refusals:** the code rejects a tool call that is impossible or unsafe and tells the LLM why. The page counts these.

## What it does not model

- Physics is simple 2D motion. There is no terrain, wheel slip model or arm motion.
- There is no real camera or vision model. An "image" is a short description of what the camera would show, with some error.
- Messages use one shared demo key set. Real robots need certificates, as in SROS 2. Re-keying after a capture is not built.
- Tools use the same shape as MCP tools but are not served over MCP yet.
- Robots estimate their own position with about 10 cm of error, and it does not drift.
- The verifier checks coverage and movement claims. It does not check free text the LLM writes.

## Moving to Gazebo and ROS 2

`Agent.step(observation)` returns wheel commands, arm commands and outgoing messages. A ROS 2 node can fill the same observation from real or Gazebo topics, and the agent code stays the same.
#
