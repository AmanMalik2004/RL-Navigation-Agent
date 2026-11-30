"""The grid world: rules, map generators and the two yardsticks.

The yardsticks are what make results checkable:
  * shortest_path(): breadth-first search, the true shortest route;
  * value_iteration(): the optimal policy for any reward scheme, computed from
    the known rules (the agents never get to see these).
"""

from __future__ import annotations

import random
from collections import deque

import numpy as np

FREE, WALL, HAZARD = 0, 1, 2
UP, RIGHT, DOWN, LEFT = range(4)
MOVES = ((-1, 0), (0, 1), (1, 0), (0, -1))

GOAL_REWARD = 10.0
STEP_REWARD = -1.0
WALL_REWARD = -5.0  # bumping into an obstacle
EDGE_REWARD = -2.0  # trying to leave the map
HAZARD_REWARD = -20.0  # and back to the start

MAX_SIDE = 30
PRESETS = ("random", "maze", "cliff", "trap", "open")


class World:
    def __init__(self, rows: int, cols: int, cells: list[int], start: int, goal: int,
                 slip: float = 0.0):
        if not (2 <= rows <= MAX_SIDE and 2 <= cols <= MAX_SIDE):
            raise ValueError(f"the map must be between 2 and {MAX_SIDE} cells on each side")
        if len(cells) != rows * cols or any(c not in (FREE, WALL, HAZARD) for c in cells):
            raise ValueError("the cell list does not match the map")
        if not (0 <= start < rows * cols and 0 <= goal < rows * cols) or start == goal:
            raise ValueError("start and goal must be two different cells on the map")
        if not 0.0 <= slip <= 0.6:
            raise ValueError("slip must be between 0 and 0.6")
        self.rows, self.cols = rows, cols
        self.cells = list(cells)
        self.cells[start] = self.cells[goal] = FREE
        self.start, self.goal, self.slip = start, goal, float(slip)
        self.compile()

    @property
    def size(self) -> int:
        return self.rows * self.cols

    def compile(self) -> None:
        """Work out every (state, action) outcome once. Call after editing cells."""
        self.version = getattr(self, "version", 0) + 1  # lets callers cache per map
        self.table = []
        for s in range(self.size):
            row, col = divmod(s, self.cols)
            outcomes = []
            for dr, dc in MOVES:
                r, c = row + dr, col + dc
                if not (0 <= r < self.rows and 0 <= c < self.cols):
                    outcomes.append((s, EDGE_REWARD, False))
                    continue
                t = r * self.cols + c
                if self.cells[t] == WALL:
                    outcomes.append((s, WALL_REWARD, False))
                elif self.cells[t] == HAZARD:
                    outcomes.append((self.start, HAZARD_REWARD, False))
                elif t == self.goal:
                    outcomes.append((t, GOAL_REWARD, True))
                else:
                    outcomes.append((t, STEP_REWARD, False))
            self.table.append(outcomes)

    def outcomes(self, action: int) -> tuple[tuple[int, float], ...]:
        """What may really happen when `action` is chosen: (actual action, probability)."""
        if not self.slip:
            return ((action, 1.0),)
        side = self.slip / 2
        return ((action, 1 - self.slip), ((action + 1) % 4, side), ((action - 1) % 4, side))

    def step(self, state: int, action: int, rng: random.Random) -> tuple[int, float, bool]:
        if self.slip and rng.random() < self.slip:
            action = (action + (1 if rng.random() < 0.5 else -1)) % 4
        return self.table[state][action]

    def distance(self, state: int) -> int:
        """Manhattan distance to the goal, ignoring walls."""
        r, c = divmod(state, self.cols)
        gr, gc = divmod(self.goal, self.cols)
        return abs(r - gr) + abs(c - gc)

    def shortest_path(self) -> list[int] | None:
        """States from start to goal avoiding walls and hazards, or None."""
        parent = {self.start: None}
        queue = deque([self.start])
        while queue:
            s = queue.popleft()
            if s == self.goal:
                path = []
                while s is not None:
                    path.append(s)
                    s = parent[s]
                return path[::-1]
            for t, reward, _done in self.table[s]:
                # walls and edges leave t == s; hazards lead to the start, already seen
                if reward in (STEP_REWARD, GOAL_REWARD) and t not in parent:
                    parent[t] = s
                    queue.append(t)
        return None

    def to_dict(self) -> dict:
        return {"rows": self.rows, "cols": self.cols, "cells": self.cells,
                "start": self.start, "goal": self.goal, "slip": self.slip}


def value_iteration(world: World, gamma: float = 0.99, shaping=None,
                    tolerance: float = 1e-9) -> tuple[np.ndarray, np.ndarray]:
    """Optimal state values and Q-values under the world's rules (plus shaping)."""
    n = world.size
    nxt = np.zeros((n, 4), dtype=np.int64)
    rew = np.zeros((n, 4))
    cont = np.ones((n, 4))
    for s in range(n):
        for a, (t, r, done) in enumerate(world.table[s]):
            nxt[s, a], cont[s, a] = t, 0.0 if done else 1.0
            rew[s, a] = shaping(world, s, t, r, done, gamma) if shaping else r

    mix = np.zeros((4, 4))  # chosen action -> probability of each actual move
    for a in range(4):
        for actual, p in world.outcomes(a):
            mix[a, actual] += p

    v = np.zeros(n)
    for _ in range(20_000):
        q = (rew + gamma * cont * v[nxt]) @ mix.T
        new = q.max(axis=1)
        new[world.goal] = 0.0  # the episode is over there
        delta = np.abs(new - v).max()
        v = new
        if delta < tolerance:
            break
    return v, (rew + gamma * cont * v[nxt]) @ mix.T


# ---- generators ------------------------------------------------------------

def _random_cells(rows, cols, density, hazards, rng):
    cells = []
    for _ in range(rows * cols):
        roll = rng.random()
        cells.append(HAZARD if roll < hazards else WALL if roll < hazards + density else FREE)
    return cells


def _random_world(rows, cols, density, hazards, slip, rng) -> World:
    """Unlike version 1, a map is only returned if the goal can be reached."""
    for _ in range(400):
        cells = _random_cells(rows, cols, density, hazards, rng)
        start, goal = rng.sample(range(rows * cols), 2)
        world = World(rows, cols, cells, start, goal, slip)
        if world.distance(start) < (rows + cols) // 3:
            continue
        if world.shortest_path():
            return world
    raise ValueError("could not make a solvable map: lower the obstacle density")


def _maze(rows, cols, slip, rng) -> World:
    cells = [WALL] * (rows * cols)
    visited, stack = {(0, 0)}, [(0, 0)]
    cells[0] = FREE
    while stack:
        r, c = stack[-1]
        options = [
            (r + 2 * dr, c + 2 * dc, r + dr, c + dc)
            for dr, dc in MOVES
            if 0 <= r + 2 * dr < rows and 0 <= c + 2 * dc < cols
            and (r + 2 * dr, c + 2 * dc) not in visited
        ]
        if not options:
            stack.pop()
            continue
        nr, nc, wr, wc = rng.choice(options)
        cells[wr * cols + wc] = cells[nr * cols + nc] = FREE
        visited.add((nr, nc))
        stack.append((nr, nc))
    far = max(visited, key=lambda p: p[0] + p[1])
    return World(rows, cols, cells, 0, far[0] * cols + far[1], slip)


def _cliff(rows, cols, slip) -> World:
    """Sutton and Barto's cliff walk: the short way runs along a drop."""
    cells = [FREE] * (rows * cols)
    for c in range(1, cols - 1):
        cells[(rows - 1) * cols + c] = HAZARD
    return World(rows, cols, cells, (rows - 1) * cols, rows * cols - 1, slip)


def _trap(rows, cols, slip) -> World:
    """A wall cup around the goal, open on the far side: closer is not better."""
    gr, gc = rows // 2, max(2, min(cols * 2 // 3, cols - 3))
    # the biggest cup that still leaves a way round it
    for reach in range(max(1, rows // 3), 0, -1):
        cells = [FREE] * (rows * cols)
        for r in range(gr - reach, gr + reach + 1):
            if 0 <= r < rows:
                cells[r * cols + gc - 1] = WALL
        for c in range(gc - 1, min(cols, gc + 2)):
            for r in (gr - reach, gr + reach):
                if 0 <= r < rows:
                    cells[r * cols + c] = WALL
        world = World(rows, cols, cells, gr * cols, gr * cols + gc, slip)
        if world.shortest_path():
            return world
    raise ValueError("this map is too small for the trap")


def make_world(preset: str = "random", rows: int = 10, cols: int = 10, density: float = 0.2,
               hazards: float = 0.0, slip: float = 0.0, seed: int | None = None) -> World:
    rng = random.Random(seed)
    if not (2 <= rows <= MAX_SIDE and 2 <= cols <= MAX_SIDE):
        raise ValueError(f"the map must be between 2 and {MAX_SIDE} cells on each side")
    if preset == "random":
        if not (0 <= density <= 0.5 and 0 <= hazards <= 0.3):
            raise ValueError("density must be 0-0.5 and hazards 0-0.3")
        return _random_world(rows, cols, density, hazards, slip, rng)
    if preset == "maze":
        return _maze(rows, cols, slip, rng)
    if preset in ("cliff", "trap") and (rows < 4 or cols < 5):
        raise ValueError(f"the {preset} map needs at least 4 rows and 5 columns")
    if preset == "cliff":
        return _cliff(rows, cols, slip)
    if preset == "trap":
        return _trap(rows, cols, slip)
    if preset == "open":
        return World(rows, cols, [FREE] * (rows * cols), 0, rows * cols - 1, slip)
    raise ValueError(f"unknown preset {preset!r}: choose from {', '.join(PRESETS)}")
