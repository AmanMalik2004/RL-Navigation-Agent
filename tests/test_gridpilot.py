import random
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gridpilot.agents import AGENTS, make_agent  # noqa: E402
from gridpilot.cli import server  # noqa: E402
from gridpilot.session import Session  # noqa: E402
from gridpilot.training import (  # noqa: E402
    SHAPINGS, Trainer, evaluate, greedy_path, potential_shaping,
)
from gridpilot.world import (  # noqa: E402
    FREE, HAZARD, HAZARD_REWARD, PRESETS, RIGHT, UP, WALL, World, make_world, value_iteration,
)


def corridor(slip=0.0):
    # S . . G   on one row, with a free row below
    return World(2, 4, [FREE] * 8, 0, 3, slip)


def test_rules():
    w = World(2, 3, [FREE, WALL, FREE, FREE, HAZARD, FREE], 0, 2)
    assert w.table[0][UP] == (0, -2.0, False)  # off the map
    assert w.table[0][RIGHT] == (0, -5.0, False)  # wall
    assert w.table[3][RIGHT] == (0, HAZARD_REWARD, False)  # hazard sends you back
    assert w.table[5][UP] == (2, 10.0, True)


@pytest.mark.parametrize("preset", PRESETS)
def test_every_generated_map_is_solvable(preset):
    # regression: the trap used to wall the goal in completely on short maps
    for rows in range(4, 31, 2 if preset == "random" else 1):
        for cols in range(5, 31, 3):
            world = make_world(preset, rows, cols, 0.3, seed=rows * cols)
            assert world.shortest_path(), f"{preset} {rows}x{cols}"
    for seed in range(20):
        assert make_world(preset, 9, 11, 0.3, seed=seed).shortest_path()


def test_maps_are_reproducible():
    a, b = make_world("random", seed=3), make_world("random", seed=3)
    assert a.to_dict() == b.to_dict()


def test_value_iteration_finds_the_shortest_route():
    for seed in range(25):
        world = make_world("random", 8, 8, 0.25, seed=seed)
        _v, q = value_iteration(world)
        path, reached = greedy_path(world, q)
        assert reached and len(path) == len(world.shortest_path())


def test_potential_shaping_keeps_the_optimal_route():
    for seed in range(25):
        world = make_world("random", 8, 8, 0.25, seed=seed)
        _v, q = value_iteration(world, 0.99, potential_shaping)
        path, reached = greedy_path(world, q)
        assert reached and len(path) == len(world.shortest_path())


def test_version_1_reward_can_make_never_arriving_optimal():
    # the long maze route strays far from the goal; with a per-step distance
    # penalty, circling near the goal for ever scores better than finishing
    from gridpilot.training import distance_shaping

    world = make_world("maze", 21, 21, seed=0)
    assert not greedy_path(world, value_iteration(world, 0.99, distance_shaping)[1])[1]
    assert greedy_path(world, value_iteration(world, 0.99, potential_shaping)[1])[1]


@pytest.mark.parametrize("algorithm", AGENTS)
def test_each_algorithm_learns_the_shortest_route(algorithm):
    world = make_world("random", 7, 7, 0.2, seed=11)
    agent = make_agent(algorithm, world.size, seed=1)
    trainer = Trainer(world, agent, "potential", seed=2)
    for _ in range(1200):
        trainer.run_episode()
    assert evaluate(world, agent.table())["optimal"], algorithm


def test_training_is_reproducible():
    def run():
        world = make_world("random", seed=5)
        agent = make_agent("dyna-q", world.size, seed=5)
        trainer = Trainer(world, agent, seed=6)
        return [trainer.run_episode() for _ in range(50)], agent.table().copy()

    (first, q1), (second, q2) = run(), run()
    assert first == second and np.array_equal(q1, q2)


def test_episodes_are_scored_in_task_rewards_whatever_the_shaping():
    returns = []
    for shaping in SHAPINGS:
        world = corridor()
        agent = make_agent("q-learning", world.size, epsilon=0, epsilon_min=0, seed=0)
        agent.q[:, RIGHT] = 1.0
        returns.append(Trainer(world, agent, shaping, seed=0).run_episode()[0])
    assert returns == [8.0, 8.0, 8.0]  # -1, -1, +10


def test_untrained_ties_are_broken_at_random():
    agent = make_agent("q-learning", 4, epsilon=0, epsilon_min=0, seed=0)
    assert {agent.act(0) for _ in range(200)} == {0, 1, 2, 3}


def test_slip_moves_sideways_sometimes():
    world = make_world("open", 5, 5, slip=0.4)
    rng = random.Random(0)
    ends = [world.step(12, RIGHT, rng)[0] for _ in range(4000)]
    assert ends.count(13) / 4000 == pytest.approx(0.6, abs=0.03)
    assert set(ends) == {7, 13, 17}


def test_session_edit_keeps_knowledge_and_reports_errors():
    session = Session(seed=1)
    session.handle({"cmd": "new_world", "preset": "open", "rows": 5, "cols": 5})
    reply = session.handle({"cmd": "train", "episodes": 400})
    assert reply["ok"] and len(reply["episodes"]) == 400 and reply["evaluation"]["optimal"]
    learned = session.trainer.agent.table().copy()
    edited = session.handle({"cmd": "edit", "cell": 6, "kind": "wall"})
    assert edited["world"]["cells"][6] == WALL
    assert np.array_equal(session.trainer.agent.table(), learned)
    assert session.handle({"cmd": "edit", "cell": 99, "kind": "wall"})["ok"] is False
    assert session.handle({"cmd": "nope"})["ok"] is False
    assert session.handle({"cmd": "configure", "algorithm": "magic"})["ok"] is False
    assert session.settings["algorithm"] == "q-learning"  # unchanged after a bad request
    assert session.handle({"cmd": "fly"})["flight"][0] == session.world.start


def test_session_speaks_json():
    import json

    reply = json.loads(Session(seed=2).handle_json('{"cmd": "snapshot"}'))
    assert reply["ok"] and len(reply["values"]) == 100


def test_walled_in_goal_is_reported_not_crashed():
    session = Session(seed=3)
    session.handle({"cmd": "new_world", "preset": "open", "rows": 5, "cols": 5})
    session.handle({"cmd": "edit", "cell": 19, "kind": "wall"})
    reply = session.handle({"cmd": "edit", "cell": 23, "kind": "wall"})
    assert reply["evaluation"]["shortest"] is None
    assert session.handle({"cmd": "train", "episodes": 5})["ok"]


def test_local_server_serves_the_page_and_package_but_nothing_else():
    httpd = server(0)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        assert b"GridPilot" in urllib.request.urlopen(f"{base}/").read()
        assert b"class Session" in urllib.request.urlopen(f"{base}/gridpilot/session.py").read()
        for bad in ("/gridpilot/../README.md", "/gridpilot/%2e%2e/README.md", "/README.md"):
            with pytest.raises(urllib.error.HTTPError):
                urllib.request.urlopen(base + bad)
    finally:
        httpd.shutdown()
