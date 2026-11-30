"""Five tabular agents. The Q-table is a NumPy array of shape (states, 4).

Rows are read with .tolist(): plain Python comparisons on four numbers are many
times faster than NumPy calls on such a tiny array.
"""

from __future__ import annotations

import random

import numpy as np


class Agent:
    name = "agent"
    on_policy = False  # True if the update needs the action actually taken next

    def __init__(self, states: int, *, alpha: float = 0.15, gamma: float = 0.99,
                 epsilon: float = 1.0, epsilon_decay: float = 0.997,
                 epsilon_min: float = 0.01, seed: int | None = None):
        if not (0 < alpha <= 1 and 0 < gamma <= 1 and 0 < epsilon_decay <= 1
                and 0 <= epsilon_min <= epsilon <= 1):
            raise ValueError("learning parameters are out of range")
        self.alpha, self.gamma = alpha, gamma
        self.epsilon, self.epsilon_decay, self.epsilon_min = epsilon, epsilon_decay, epsilon_min
        self.rng = random.Random(seed)
        self.q = np.zeros((states, 4))

    def row(self, state: int) -> list[float]:
        return self.q[state].tolist()

    def act(self, state: int) -> int:
        """Epsilon-greedy, breaking ties at random (version 1 always went up)."""
        if self.rng.random() < self.epsilon:
            return self.rng.randrange(4)
        row = self.row(state)
        best = max(row)
        return self.rng.choice([a for a in range(4) if row[a] == best])

    def learn(self, s: int, a: int, r: float, s2: int, a2: int | None, done: bool) -> None:
        target = r if done else r + self.gamma * self.future(s2, a2)
        self.q[s, a] += self.alpha * (target - self.q[s, a])

    def future(self, s2: int, a2: int | None) -> float:
        raise NotImplementedError

    def end_episode(self) -> None:
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def table(self) -> np.ndarray:
        """The Q-values used to judge the greedy policy."""
        return self.q


class QLearning(Agent):
    """Off-policy: assumes it will behave perfectly from the next state on."""

    name = "q-learning"

    def future(self, s2, a2):
        return max(self.row(s2))


class Sarsa(Agent):
    """On-policy: learns the value of what it actually does, exploration included."""

    name = "sarsa"
    on_policy = True

    def future(self, s2, a2):
        return self.q[s2, a2]


class ExpectedSarsa(Agent):
    """Like SARSA, but averages over the next action instead of sampling it."""

    name = "expected-sarsa"

    def future(self, s2, a2):
        row = self.row(s2)
        return (1 - self.epsilon) * max(row) + self.epsilon * sum(row) / 4


class DoubleQ(Agent):
    """Two tables, one picks and the other values, to curb over-optimism."""

    name = "double-q"

    def __init__(self, states, **kwargs):
        super().__init__(states, **kwargs)
        self.q2 = np.zeros((states, 4))

    def row(self, state):
        return [x + y for x, y in zip(self.q[state].tolist(), self.q2[state].tolist())]

    def learn(self, s, a, r, s2, a2, done):
        first, second = (self.q, self.q2) if self.rng.random() < 0.5 else (self.q2, self.q)
        target = r
        if not done:
            row = first[s2].tolist()
            target += self.gamma * second[s2, row.index(max(row))]
        first[s, a] += self.alpha * (target - first[s, a])

    def table(self):
        return (self.q + self.q2) / 2


class DynaQ(QLearning):
    """Q-learning that also rehearses remembered moves after every real one."""

    name = "dyna-q"

    def __init__(self, states, planning_steps: int = 10, **kwargs):
        super().__init__(states, **kwargs)
        self.planning_steps = planning_steps
        self.model: dict[tuple[int, int], tuple[float, int, bool]] = {}
        self.seen: list[tuple[int, int]] = []

    def learn(self, s, a, r, s2, a2, done):
        super().learn(s, a, r, s2, a2, done)
        if (s, a) not in self.model:
            self.seen.append((s, a))
        self.model[(s, a)] = (r, s2, done)
        for _ in range(self.planning_steps):
            key = self.seen[int(self.rng.random() * len(self.seen))]
            reward, after, over = self.model[key]
            super().learn(key[0], key[1], reward, after, None, over)


AGENTS: dict[str, type[Agent]] = {
    cls.name: cls for cls in (QLearning, Sarsa, ExpectedSarsa, DoubleQ, DynaQ)
}


def make_agent(name: str, states: int, **kwargs) -> Agent:
    if name not in AGENTS:
        raise ValueError(f"unknown algorithm {name!r}: choose from {', '.join(AGENTS)}")
    if name != "dyna-q":
        kwargs.pop("planning_steps", None)
    return AGENTS[name](states, **kwargs)
