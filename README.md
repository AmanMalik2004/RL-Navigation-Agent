# GridPilot

**Reinforcement learning agents that learn to fly a grid, built from scratch and checked against
the true optimum.**

**[Fly it in your browser →](https://amanmalik2004.github.io/GridPilot/)**

![The GridPilot cockpit: a learned route in magenta matching the shortest route, with live instruments](docs/screenshot.png)

The agent starts knowing nothing about the map. It explores, collects rewards and penalties, and
gradually learns a route to the goal. GridPilot shows that happening live and, more importantly,
checks the result: every learned route is compared with the true shortest route, and every reward
scheme is checked to see whether it changes what "optimal" means.

The web app runs **the same Python package the tests run**, inside your browser via Pyodide. There
is no server and nothing to install to try it.

## What is in it

- **Five learners**, each written from scratch: Q-learning, SARSA, Expected SARSA, Double
  Q-learning and Dyna-Q (which rehearses remembered moves between real ones).
- **Three reward schemes**: none, the per-step distance penalty from version 1, and
  potential-based shaping (Ng, Harada and Russell, 1999), which provably cannot change the optimal
  policy.
- **Yardsticks the agents never see**: breadth-first search for the shortest route, and value
  iteration for the optimal policy under any reward, with or without crosswind.
- **Maps**: random obstacles (always solvable), mazes, the classic cliff walk, a trap where moving
  closer is not better, and an open field. Crosswind makes moves slip sideways.
- **Paint the map while it learns** and watch the agent adapt to a new wall.
- **Flight recorder**: keep learning curves and compare algorithms on the same map.

## Run it

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m gridpilot serve                 # http://127.0.0.1:8020 (opens by itself)
python -m gridpilot train --map maze --rows 15 --cols 15 --algorithm dyna-q
python -m gridpilot benchmark             # the experiments below, about 2 minutes
```

The web page loads Pyodide from a CDN the first time, so it needs an internet connection once.

## What the experiments found

All runs are seeded; `python -m gridpilot benchmark` reproduces them and writes
[`eval/benchmark.json`](eval/benchmark.json).

**1. Version 1's reward can make never arriving the optimal behaviour.** Each map was solved
exactly with value iteration under each reward, so no learning noise is involved.

| Maps | No shaping | Distance penalty (v1) | Potential-based |
|---|---|---|---|
| 200 random 10×10 | 0 | 0 | 0 |
| 220 mazes, 5×5 to 25×25 | 0 | **8 never arrive** | 0 |

*Each cell counts the maps where the reward's optimal policy is not the shortest route.*

On open maps the distance penalty is harmless. In a maze, though, the only route strays far from
the goal, and with a penalty on every step for being far away, circling near the goal for ever
scores better than flying the real route. Potential-based shaping gives the same hint toward the
goal without that risk.

**2. Shaping speeds learning up.** Shown here: the median number of episodes until the greedy route
was first the shortest one, on 20 random 10×10 maps with 600 episodes each. The route was checked
every 10 episodes, so 10 is the floor.

| Algorithm | No shaping | Distance (v1) | Potential-based |
|---|---|---|---|
| Q-learning | 30 | 30 | **10** |
| SARSA | 55 | 60 | **20** |
| Expected SARSA | 65 | 60 | **10** |
| Double Q-learning | 50 | 30 | **10** |
| Dyna-Q | 10 | 10 | 10 |

Every combination found the shortest route on all 20 maps at some point. At the end of training,
SARSA and Expected SARSA with potential shaping were on a shortest route on 18 of 20 maps (all others
on 20 of 20). The on-policy learners still explore a little, so they can settle for a slightly
safer route.

**3. Cliff walk** (20 seeds, 500 episodes, 10% exploration throughout): Q-learning learns the
13-step route along the edge, SARSA the safer 17-step route, and Expected SARSA a 15-step one.
Falling costs −20 here rather than the textbook's −100, so the reward gap while training is small:
−11.2, −11.1 and −7.1 per episode respectively.

## What changed from version 1

- The README's `python main.py` pointed at a file that did not exist.
- Maps could have no route to the goal; they are now always solvable (tested over every size).
- Ties between equally good actions always went "up"; they are now broken at random.
- Training touched Tkinter widgets from a background thread, which Tkinter does not support.
- The Tkinter desktop app is replaced by the web cockpit. The original code is in the git history.

## Layout

```
gridpilot/  world.py (rules, maps, BFS, value iteration), agents.py, training.py,
            session.py (everything the UI calls), benchmark.py, cli.py
web/        the cockpit: index.html, app.js, worker.js (runs Python via Pyodide)
tests/      pytest, no browser needed
```

## Limitations

- Tabular methods: the agent learns one map at a time and has to relearn on a new one. Nothing
  here generalises across maps the way a neural network policy could.
- Benchmarks use 10×10 maps and 20 seeds; bigger maps need far more episodes.
- The browser version is slower than native Python, and very large maps (30×30 with crosswind) can
  make the instruments lag.

The original course report is `RL_Navigation_Agent_Report.pdf`.
