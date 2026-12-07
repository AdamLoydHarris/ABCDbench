# -*- coding: utf-8 -*-
"""
Created on Mon Oct 26 2026

@author: aharris

ABCD loops and the task sequence of one run.

Same enumeration as Taskspace_abstraction_RNNs/src/taskspace_rnns/tasks.py:40-45: a loop is
an ordered set of distinct nodes, stored once as the rotation that starts at its smallest node
(756 ABCD loops on the full maze). A random rotation then decides which node is A.
"""
# %%
import itertools

import numpy as np

from abcdbench.maze import NODES


def enumerate_loops(period=4, nodes=NODES):
    """All loops of `period` distinct nodes, one canonical rotation each. (n_loops, period)"""
    loops = {min(p[i:] + p[:i] for i in range(period))
             for p in itertools.permutations(nodes, period)}
    return np.array(sorted(loops))


def draw_run(rng, n_sessions=20, period=4):
    """
    Tasks of one run: n_sessions distinct loops (no loop repeats, in any rotation), each with a
    random rotation and a random non-goal start node.
    Returns a list of {'goals': (A, B, C, D), 'start': node}.
    """
    loops = enumerate_loops(period)
    tasks = []
    for i in rng.choice(len(loops), size=n_sessions, replace=False):
        goals = np.roll(loops[i], -rng.integers(period))
        start = rng.choice([n for n in NODES if n not in goals])
        tasks.append({'goals': tuple(int(g) for g in goals), 'start': int(start)})
    return tasks
