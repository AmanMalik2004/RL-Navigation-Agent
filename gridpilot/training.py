"""Reward shaping, the training loop and honest evaluation of what was learned."""

from __future__ import annotations

import random

import numpy as np

from gridpilot.agents import Agent
from gridpilot.world import STEP_REWARD, World, value_iteration


def no_shaping(world, s, s2, reward, done, gamma):
    return reward


def distance_shaping(world, s, s2, reward, done, gamma):
    """Version 1's reward: every ordinary step also costs 0.05 per cell of distance."""
    if reward == STEP_REWARD and not done:
        return reward - 0.05 * world.distance(s2)
    return reward


def potential_shaping(world, s, s2, reward, done, gamma):
    """Ng, Harada and Russell (1999): adding gamma*phi(s') - phi(s) cannot change
    which policy is optimal. Here phi is minus the distance to the goal."""
    return reward + gamma * -world.distance(s2) - -world.distance(s)


SHAPINGS = {"none": no_shaping, "distance": distance_shaping, "potential": potential_shaping}


class Trainer:
    def __init__(self, world: World, agent: Agent, shaping: str = "potential",
                 max_steps: int | None = None, seed: int | None = None):
        if shaping not in SHAPINGS:
            raise ValueError(f"unknown shaping {shaping!r}: choose from {', '.join(SHAPINGS)}")
        self.world, self.agent, self.shaping = world, agent, shaping
        self.max_steps = max_steps or world.size * 4
        self.rng = random.Random(seed)
        self.visits = np.zeros(world.size, dtype=np.int64)
        self.episode = 0

    def run_episode(self) -> tuple[float, int, bool]:
        """(return in task rewards, steps, reached the goal). Shaping affects
        what the agent learns from, never how the episode is scored."""
        world, agent, shape = self.world, self.agent, SHAPINGS[self.shaping]
        s = world.start
        a = agent.act(s)
        total, done, steps = 0.0, False, 0
        visits = [s]
        while steps < self.max_steps and not done:
            s2, reward, done = world.step(s, a, self.rng)
            a2 = agent.act(s2) if agent.on_policy and not done else None
            agent.learn(s, a, shape(world, s, s2, reward, done, agent.gamma), s2, a2, done)
            s = s2
            a = a2 if a2 is not None else (0 if done else agent.act(s))
            total += reward
            steps += 1
            visits.append(s)
        np.add.at(self.visits, visits, 1)
        agent.end_episode()
        self.episode += 1
        return total, steps, done


def greedy_actions(q: np.ndarray) -> list[int | None]:
    """Best action per state, or None where nothing has been learned."""
    return [None if not row.any() else int(row.argmax()) for row in q]


def greedy_path(world: World, q: np.ndarray) -> tuple[list[int], bool]:
    """Follow the greedy policy without slipping. (states visited, reached goal)."""
    s, path, seen = world.start, [world.start], {world.start}
    while s != world.goal:
        row = q[s]
        if not row.any():
            return path, False
        s2, _reward, _done = world.table[s][int(row.argmax())]
        path.append(s2)
        if s2 in seen:
            return path, False  # going round in circles
        seen.add(s2)
        s = s2
    return path, True


def _rollouts(world: World, q: np.ndarray, count: int, seed: int) -> tuple[float, float]:
    """(share of flights that arrive, mean steps of those) with slipping on."""
    rng = random.Random(seed)
    limit, arrived = world.size * 4, []
    policy = q.argmax(axis=1).tolist()
    for _ in range(count):
        s = world.start
        for step in range(1, limit + 1):
            s, _r, done = world.step(s, policy[s], rng)
            if done:
                arrived.append(step)
                break
    return len(arrived) / count, (sum(arrived) / len(arrived) if arrived else 0.0)


def evaluate(world: World, q: np.ndarray, gamma: float = 0.99, cache: dict | None = None) -> dict:
    """Compare the learned greedy policy with the best possible one. Pass the same
    cache dict between calls to skip re-solving a map that has not changed."""
    path, reached = greedy_path(world, q)
    shortest = world.shortest_path()
    result = {
        "route": path, "reached": reached,
        "length": len(path) - 1 if reached else None,
        "shortest": len(shortest) - 1 if shortest else None,
        "shortest_route": shortest or [],
    }
    if world.slip:
        key = (id(world), world.version, gamma)
        if cache is None or key not in cache:
            _v, best_q = value_iteration(world, gamma)
            best = _rollouts(world, best_q, 200, 7)
            if cache is not None:
                cache.clear()
                cache[key] = best
        else:
            best = cache[key]
        result["success_rate"], result["mean_steps"] = _rollouts(world, q, 200, 7)
        result["best_success_rate"], result["best_mean_steps"] = best
        result["optimal"] = result["success_rate"] >= result["best_success_rate"] - 0.02 and (
            result["mean_steps"] <= result["best_mean_steps"] * 1.05)
    else:
        result["optimal"] = bool(reached and result["length"] == result["shortest"])
    return result
