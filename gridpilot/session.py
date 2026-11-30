"""The whole cockpit behind one method: handle(command) -> reply.

The web UI runs this file inside the browser (Pyodide). Tests run it natively,
so the logic the page uses is the logic that is tested.
"""

from __future__ import annotations

import json
import random

from gridpilot.agents import AGENTS, make_agent
from gridpilot.training import SHAPINGS, Trainer, evaluate, greedy_actions
from gridpilot.world import FREE, HAZARD, PRESETS, WALL, World, make_world

DEFAULTS = {
    "algorithm": "q-learning", "shaping": "potential", "alpha": 0.15, "gamma": 0.99,
    "epsilon_decay": 0.997, "epsilon_min": 0.01, "planning_steps": 10,
}


class Session:
    def __init__(self, seed: int | None = None):
        self.seeds = random.Random(seed)
        self.settings = dict(DEFAULTS)
        self.best_cache: dict = {}
        self.world = make_world("random", 10, 10, 0.2, seed=self._seed())
        self.new_agent()

    def _seed(self) -> int:
        return self.seeds.randrange(1_000_000)

    def new_agent(self) -> None:
        s = self.settings
        agent = make_agent(
            s["algorithm"], self.world.size, alpha=s["alpha"], gamma=s["gamma"],
            epsilon_decay=s["epsilon_decay"], epsilon_min=s["epsilon_min"],
            planning_steps=s["planning_steps"], seed=self._seed())
        self.trainer = Trainer(self.world, agent, s["shaping"], seed=self._seed())

    # ---- commands --------------------------------------------------------

    def cmd_new_world(self, preset="random", rows=10, cols=10, density=0.2, hazards=0.0,
                      slip=0.0, seed=None):
        seed = self._seed() if seed is None else int(seed)
        self.world = make_world(preset, int(rows), int(cols), float(density), float(hazards),
                                float(slip), seed)
        self.new_agent()
        return {"seed": seed, **self.cmd_snapshot()}

    def cmd_configure(self, **changes):
        unknown = set(changes) - set(DEFAULTS)
        if unknown:
            raise ValueError(f"unknown setting: {', '.join(sorted(unknown))}")
        previous = dict(self.settings)
        self.settings.update(changes)
        self.settings["planning_steps"] = int(self.settings["planning_steps"])
        try:
            if self.settings["shaping"] not in SHAPINGS:
                raise ValueError("unknown shaping")
            self.new_agent()
        except Exception:
            self.settings = previous
            raise
        return self.cmd_snapshot()

    def cmd_reset_agent(self):
        self.new_agent()
        return self.cmd_snapshot()

    def cmd_edit(self, cell, kind):
        """Change the map under the agent. It keeps what it has learned and must adapt."""
        w, cell = self.world, int(cell)
        if not 0 <= cell < w.size:
            raise ValueError("that cell is outside the map")
        cells, start, goal = list(w.cells), w.start, w.goal
        if kind in ("wall", "hazard", "free"):
            if cell in (start, goal):
                return self.cmd_snapshot()
            cells[cell] = {"wall": WALL, "hazard": HAZARD, "free": FREE}[kind]
        elif kind == "start" and cell != goal:
            start = cell
        elif kind == "goal" and cell != start:
            goal = cell
        elif kind not in ("start", "goal"):
            raise ValueError(f"unknown tool {kind!r}")
        changed = World(w.rows, w.cols, cells, start, goal, w.slip)
        w.cells, w.start, w.goal = changed.cells, changed.start, changed.goal
        w.compile()
        return self.cmd_snapshot()

    def cmd_train(self, episodes=10):
        episodes = max(1, min(int(episodes), 2000))
        results = [self.trainer.run_episode() for _ in range(episodes)]
        return {
            "episodes": [[round(r, 1), steps, int(done)] for r, steps, done in results],
            **self.cmd_snapshot(),
        }

    def cmd_fly(self):
        """One flight with no exploration (the map may still make it slip)."""
        world, q = self.world, self.trainer.agent.table()
        s, states, total = world.start, [world.start], 0.0
        seen: dict[int, int] = {}
        for _ in range(world.size * 4):
            if s == world.goal or not q[s].any():
                break
            seen[s] = seen.get(s, 0) + 1
            if not world.slip and seen[s] > 1:
                break  # a deterministic loop never ends
            s, reward, _done = world.step(s, int(q[s].argmax()), self.trainer.rng)
            states.append(s)
            total += reward
        return {"flight": states, "arrived": s == world.goal, "reward": round(total, 1)}

    def cmd_snapshot(self):
        trainer = self.trainer
        q = trainer.agent.table()
        result = evaluate(self.world, q, self.settings["gamma"], self.best_cache)
        learned = q.any(axis=1)
        return {
            "world": self.world.to_dict(),
            "values": [round(float(v), 3) if ok else None for v, ok in zip(q.max(axis=1), learned)],
            "policy": greedy_actions(q),
            "visits": trainer.visits.tolist(),
            "episode": trainer.episode,
            "epsilon": round(trainer.agent.epsilon, 4),
            "settings": self.settings,
            "evaluation": result,
        }

    def cmd_options(self):
        return {"algorithms": list(AGENTS), "shapings": list(SHAPINGS), "presets": list(PRESETS),
                "settings": self.settings}

    def handle(self, command: dict) -> dict:
        args = dict(command)
        name = args.pop("cmd", "")
        method = getattr(self, f"cmd_{name}", None)
        if method is None:
            return {"ok": False, "error": f"unknown command {name!r}"}
        try:
            return {"ok": True, "cmd": name, **method(**args)}
        except (ValueError, TypeError) as error:
            return {"ok": False, "cmd": name, "error": str(error)}

    def handle_json(self, text: str) -> str:
        return json.dumps(self.handle(json.loads(text)))
