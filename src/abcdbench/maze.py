# -*- coding: utf-8 -*-
"""
Created on Mon Oct 26 2026

@author: aharris

The 3x3 grid maze, at node level. One move = one step (the RNN maze counts node -> edge -> node
as 2 steps; here edges are not places).

    1 -- 2 -- 3
    |    |    |
    4 -- 5 -- 6
    |    |    |
    7 -- 8 -- 9

- nodes 1-9 row-major, 1 top-left (same numbering as the mice, the RNN repo and the mouse code)
- actions N/E/S/W, North is up
- walking into a wall leaves the agent where it is; the step is still spent
"""
# %%
import numpy as np

NODES = tuple(range(1, 10))
ACTIONS = ('N', 'E', 'S', 'W')
DELTAS = {'N': (-1, 0), 'E': (0, 1), 'S': (1, 0), 'W': (0, -1)}


def rc(node):
    """(row, col), 0-based, of a node"""
    return divmod(node - 1, 3)


def node_at(r, c):
    return 3 * r + c + 1


def move(node, action):
    """Node reached by `action` from `node`; a wall bump leaves the agent in place."""
    r, c = rc(node)
    dr, dc = DELTAS[action]
    if 0 <= r + dr < 3 and 0 <= c + dc < 3:
        return node_at(r + dr, c + dc)
    return node


def dist(a, b):
    """Shortest path length in moves: Manhattan distance on the open grid."""
    (ra, ca), (rb, cb) = rc(a), rc(b)
    return abs(ra - rb) + abs(ca - cb)


def on_shortest_path(x, a, b):
    """True if node x lies on some shortest path from a to b (endpoints included)."""
    return dist(a, x) + dist(x, b) == dist(a, b)


def toward(node, target):
    """Actions that reduce the distance to target (empty when already there)."""
    return [a for a in ACTIONS if dist(move(node, a), target) < dist(node, target)]


def collapse(nodes):
    """Remove consecutive repeats (wall bumps), as the mouse code's unique_adjacent does."""
    nodes = list(nodes)
    return [n for i, n in enumerate(nodes) if i == 0 or n != nodes[i - 1]]


DIST = np.array([[dist(a, b) for b in NODES] for a in NODES])   # DIST[a - 1, b - 1]
