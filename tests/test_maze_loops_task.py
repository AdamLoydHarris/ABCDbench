# -*- coding: utf-8 -*-
"""
Created on Mon Oct 26 2026

@author: aharris

Maze moves and walls, the loop pool, run sequences, and session rewards.
"""
import numpy as np

from abcdbench.loops import draw_run, enumerate_loops
from abcdbench.maze import NODES, collapse, dist, move, on_shortest_path, toward
from abcdbench.task import Session, reward_steps


def test_moves_and_walls():
    assert move(5, 'N') == 2 and move(5, 'E') == 6 and move(5, 'S') == 8 and move(5, 'W') == 4
    assert move(1, 'N') == 1 and move(1, 'W') == 1 and move(9, 'S') == 9 and move(3, 'E') == 3


def test_distances_and_routes():
    assert dist(1, 9) == 4 and dist(2, 8) == 2 and dist(4, 4) == 0
    assert on_shortest_path(5, 1, 9) and on_shortest_path(3, 1, 9) and not on_shortest_path(4, 3, 9)
    for a in NODES:
        for b in NODES:
            for action in toward(a, b):
                assert dist(move(a, action), b) == dist(a, b) - 1


def test_collapse_removes_wall_bumps():
    assert collapse([4, 4, 1, 1, 2]) == [4, 1, 2]


def test_loop_pool():
    loops = enumerate_loops()
    assert len(loops) == 756                                     # same count as the RNN repo
    assert all(loop[0] == loop.min() for loop in loops)
    assert len({tuple(loop) for loop in loops}) == 756


def test_run_draws_distinct_loops_and_nongoal_starts():
    rng = np.random.default_rng(0)
    tasks = draw_run(rng)
    canonical = {min(tuple(np.roll(t['goals'], -k)) for k in range(4)) for t in tasks}
    assert len(tasks) == 20 and len(canonical) == 20
    assert all(t['start'] not in t['goals'] for t in tasks)
    again = draw_run(np.random.default_rng(0))
    assert again == tasks


def test_reward_only_on_arrival_at_current_goal():
    s = Session(goals=(2, 6, 8, 4), start=5)
    assert s.step('E') == (6, 0)                                 # B is not current yet
    assert s.step('W') == (5, 0)
    assert s.step('N') == (2, 1) and s.goal == 6                 # A, then B is current
    assert s.step('N') == (2, 0)                                 # bumping on A pays nothing
    for action in 'SE':
        node, reward = s.step(action)
    assert (node, reward) == (6, 1) and s.goal == 8


def test_reward_steps_match_the_session():
    rng = np.random.default_rng(1)
    for task in draw_run(rng):
        s = Session(task['goals'], task['start'])
        path, rewarded = [task['start']], []
        for t in range(1, 200):
            node, r = s.step('NESW'[rng.integers(4)])
            path.append(node)
            if r:
                rewarded.append(t)
        assert [t for t, _ in reward_steps(task['goals'], path)] == rewarded
