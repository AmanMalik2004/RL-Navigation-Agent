"""Three experiments, all seeded and reproducible.

1. Which algorithm and reward shaping learn the shortest route, and how fast?
2. Does a reward scheme change what is optimal? (Solved exactly, no learning.)
3. The cliff walk: the safe learner against the bold one.
"""

from __future__ import annotations

import statistics
import time

from gridpilot.agents import AGENTS, make_agent
from gridpilot.training import SHAPINGS, Trainer, greedy_path
from gridpilot.world import make_world, value_iteration


def _one_run(world, algorithm, shaping, episodes, seed, check_every=10):
    agent = make_agent(algorithm, world.size, seed=seed)
    trainer = Trainer(world, agent, shaping, seed=seed + 1)
    shortest = len(world.shortest_path()) - 1
    first_optimal, returns = None, []
    for episode in range(1, episodes + 1):
        returns.append(trainer.run_episode()[0])
        if first_optimal is None and episode % check_every == 0:
            path, reached = greedy_path(world, agent.table())
            if reached and len(path) - 1 == shortest:
                first_optimal = episode
    path, reached = greedy_path(world, agent.table())
    return {
        "reached": reached, "optimal": reached and len(path) - 1 == shortest,
        "first_optimal": first_optimal, "mean_return": statistics.mean(returns),
    }


def learners(maps: int, episodes: int, size: int = 10, density: float = 0.2, log=None) -> list[dict]:
    worlds = [make_world("random", size, size, density, seed=1000 + i) for i in range(maps)]
    rows = []
    for algorithm in AGENTS:
        for shaping in SHAPINGS:
            runs = [_one_run(w, algorithm, shaping, episodes, 10 * i) for i, w in enumerate(worlds)]
            found = [r["first_optimal"] for r in runs if r["first_optimal"]]
            rows.append({
                "algorithm": algorithm, "shaping": shaping, "maps": maps, "episodes": episodes,
                "reached": sum(r["reached"] for r in runs),
                "optimal": sum(r["optimal"] for r in runs),
                "found_optimal": len(found),
                "median_episodes": statistics.median(found) if found else None,
                "mean_return": round(statistics.mean(r["mean_return"] for r in runs), 1),
            })
            if log:
                log(rows[-1])
    return rows


def _effect_maps(maps: int):
    yield "random 10x10", [make_world("random", 10, 10, 0.25, seed=5000 + i) for i in range(maps)]
    # mazes force long detours away from the goal, which is where shaping can bite
    yield "maze 5x5 to 25x25", [
        make_world("maze", side, side, seed=seed) for side in range(5, 26, 2) for seed in range(20)
    ]


def shaping_effect(maps: int, gamma: float = 0.99) -> list[dict]:
    """Solve each map exactly under each reward scheme and fly the result."""
    rows = []
    for family, worlds in _effect_maps(maps):
        for name, shaping in SHAPINGS.items():
            rows.append({"maps_kind": family, **_effect(worlds, name, shaping, gamma)})
    return rows


def _effect(worlds, name, shaping, gamma) -> dict:
    longer = lost = 0
    extra = []
    for world in worlds:
        shortest = len(world.shortest_path()) - 1
        _v, q = value_iteration(world, gamma, shaping)
        path, reached = greedy_path(world, q)
        if not reached:
            lost += 1
        elif len(path) - 1 > shortest:
            longer += 1
            extra.append(len(path) - 1 - shortest)
    return {
        "shaping": name, "maps": len(worlds), "never_arrives": lost, "longer_route": longer,
        "mean_extra_steps": round(statistics.mean(extra), 1) if extra else 0,
    }


def cliff(seeds: int, episodes: int = 500) -> list[dict]:
    rows = []
    for algorithm in ("q-learning", "sarsa", "expected-sarsa"):
        online, lengths = [], []
        for seed in range(seeds):
            world = make_world("cliff", 4, 12)
            # constant exploration, as in the textbook experiment
            agent = make_agent(algorithm, world.size, alpha=0.5, gamma=1.0, epsilon=0.1,
                               epsilon_decay=1.0, epsilon_min=0.1, seed=seed)
            trainer = Trainer(world, agent, "none", max_steps=1000, seed=seed + 99)
            returns = [trainer.run_episode()[0] for _ in range(episodes)]
            online.append(statistics.mean(returns[-100:]))
            path, reached = greedy_path(world, agent.table())
            if reached:
                lengths.append(len(path) - 1)
        rows.append({
            "algorithm": algorithm, "seeds": seeds, "episodes": episodes,
            "return_while_training": round(statistics.mean(online), 1),
            "arrived": len(lengths),
            "route_length": statistics.median(lengths) if lengths else None,
        })
    return rows


def run(maps: int = 20, episodes: int = 600, log=None) -> dict:
    started = time.time()
    results = {
        "generated": time.strftime("%Y-%m-%d"),
        "shaping_effect": shaping_effect(maps * 10),
        "cliff": cliff(maps),
        "learners": learners(maps, episodes, log=log),
    }
    results["seconds"] = round(time.time() - started)
    return results
