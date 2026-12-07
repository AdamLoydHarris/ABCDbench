# -*- coding: utf-8 -*-
"""
Created on Mon Oct 26 2026

@author: aharris

The shared task set: 20 runs x 20 sessions of (goals A-D, start), the same for every model, mode,
hint level and arm (run i always means the same 20 tasks; decision 2026-10-26).

Built once by a seeded simulated-annealing search over the 756 canonical loops, their rotations and
the start nodes (all 400 loops distinct), balancing:
- each node in each goal role A-D (target 400 / 9 = 44.4)
- each ordered transition between consecutive goals, D -> A included (target 22.2 of 1,600)
- start nodes (target 44.4)
- per half (sessions 1-10 vs 11-20): the D -> A distance mix of the 3x3 grid (24/28/16/4 of 72
  ordered pairs) and the eligibility for both matched zero-shot comparisons
- all of the above within runs 0-9 alone (the preliminary slice) as well

    python -m abcdbench.taskset --minutes 30 --seed 1 --out configs/taskset_v1.json
"""
# %%
import argparse
import collections
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from abcdbench.loops import enumerate_loops
from abcdbench.maze import NODES, dist, on_shortest_path

N_RUNS, N_SESSIONS = 20, 20
PAIRS = [(a, b) for a in NODES for b in NODES if a != b]
D_SHARE = {1: 24 / 72, 2: 28 / 72, 3: 16 / 72, 4: 4 / 72}
ELIGIBLE = {'return': 0.49, 'known': 0.56}              # shares over all rotated ABCD tasks


def eligible(goals):
    A, B, C, D = goals
    return {'return': not on_shortest_path(D, C, A) and not on_shortest_path(C, B, A),
            'known': not on_shortest_path(A, D, B) and not on_shortest_path(A, D, C)}


def imbalance(tasks, block_runs=(None, range(0, 10), range(10, 20))):
    """Squared deviations from the targets; tasks is a list of runs of {'goals', 'start'}."""
    cost = 0.0
    for runs in block_runs:
        sel = [(s, t) for r, run in enumerate(tasks) if runs is None or r in runs
               for s, t in enumerate(run)]
        n = len(sel)
        role = collections.Counter((t['goals'][k], k) for _, t in sel for k in range(4))
        cost += sum((role[(v, k)] - n / 9) ** 2 for v in NODES for k in range(4))
        trans = collections.Counter((t['goals'][k], t['goals'][(k + 1) % 4]) for _, t in sel
                                    for k in range(4))
        cost += sum((trans[p] - 4 * n / 72) ** 2 for p in PAIRS)
        starts = collections.Counter(t['start'] for _, t in sel)
        cost += sum((starts[v] - n / 9) ** 2 for v in NODES)
        for lo, hi in ((0, 10), (10, 20)):
            half = [t for s, t in sel if lo <= s < hi]
            d = collections.Counter(dist(t['goals'][3], t['goals'][0]) for t in half)
            cost += 4 * sum((d[k] - len(half) * p) ** 2 for k, p in D_SHARE.items())
            for name, share in ELIGIBLE.items():
                cost += 4 * (sum(eligible(t['goals'])[name] for t in half) - share * len(half)) ** 2
    return cost


def design(seed=1, minutes=30.0, log_every=10000):
    rng = np.random.default_rng(seed)
    loops = enumerate_loops()
    pool = list(rng.permutation(len(loops)))
    slots = [(pool.pop(), int(rng.integers(4))) for _ in range(N_RUNS * N_SESSIONS)]

    def task(slot, start=None):
        goals = tuple(int(g) for g in np.roll(loops[slot[0]], -slot[1]))
        if start is None or start in goals:
            start = int(rng.choice([n for n in NODES if n not in goals]))
        return {'goals': goals, 'start': start}

    flat = [task(s) for s in slots]
    shape = lambda f: [f[r * N_SESSIONS:(r + 1) * N_SESSIONS] for r in range(N_RUNS)]  # noqa
    current = imbalance(shape(flat))
    temperature, t0, step = 50.0, time.time(), 0
    while time.time() - t0 < 60 * minutes:
        step += 1
        i = int(rng.integers(len(flat)))
        saved = (list(slots), list(flat), list(pool))
        move = rng.integers(4)
        if move == 0:                                   # a fresh loop from the unused pool
            j = int(rng.integers(len(pool)))
            pool[j], new = slots[i][0], pool[j]
            slots[i] = (new, slots[i][1])
            flat[i] = task(slots[i], flat[i]['start'])
        elif move == 1:                                 # another rotation
            slots[i] = (slots[i][0], int(rng.integers(4)))
            flat[i] = task(slots[i], flat[i]['start'])
        elif move == 2:                                 # another start
            flat[i] = task(slots[i])
        else:                                           # swap two slots (moves tasks across halves/runs)
            k = int(rng.integers(len(flat)))
            slots[i], slots[k] = slots[k], slots[i]
            flat[i], flat[k] = flat[k], flat[i]
        new_cost = imbalance(shape(flat))
        if new_cost <= current or rng.random() < np.exp((current - new_cost) / temperature):
            current = new_cost
        else:
            slots, flat, pool = saved
        temperature = max(0.05, temperature * 0.9997)
        if log_every and step % log_every == 0:
            print(f'step {step}, cost {current:.0f}', flush=True)
    return {'version': 1, 'seed': seed, 'minutes': minutes, 'steps': step, 'cost': current,
            'runs': [[{'goals': list(t['goals']), 'start': t['start']} for t in run]
                     for run in shape(flat)]}


def digest(taskset):
    return hashlib.sha256(json.dumps(taskset['runs'], sort_keys=True).encode()).hexdigest()[:12]


def load(path='configs/taskset_v1.json'):
    from abcdbench.config import ROOT
    path = Path(path) if Path(path).is_absolute() else ROOT / path
    if not path.exists():
        return None
    taskset = json.loads(path.read_text())
    taskset['hash'] = digest(taskset)
    for run in taskset['runs']:
        for t in run:
            t['goals'] = tuple(t['goals'])
    return taskset


def balance_report(taskset):
    """The numbers the plan's balance table reports."""
    runs = taskset['runs']
    flat = [t for run in runs for t in run]
    role = collections.Counter((t['goals'][k], k) for t in flat for k in range(4))
    trans = collections.Counter((t['goals'][k], t['goals'][(k + 1) % 4]) for t in flat
                                for k in range(4))
    starts = collections.Counter(t['start'] for t in flat)
    out = {'node_role': (min(role.values()), max(role.values())),
           'transitions': (min(trans[p] for p in PAIRS), max(trans[p] for p in PAIRS)),
           'starts': (min(starts.values()), max(starts.values())),
           'distinct_loops': len({min(tuple(np.roll(t['goals'], -k)) for k in range(4))
                                  for t in flat})}
    for name, (lo, hi) in (('early', (0, 10)), ('late', (10, 20))):
        half = [run[s] for run in runs for s in range(lo, hi)]
        d = collections.Counter(dist(t['goals'][3], t['goals'][0]) for t in half)
        out[f'DA_distance_{name}'] = {k: d[k] for k in sorted(D_SHARE)}
        for comp in ELIGIBLE:
            out[f'{comp}_eligible_{name}'] = round(np.mean([eligible(t['goals'])[comp]
                                                            for t in half]), 3)
    pre = [t for run in runs[:10] for t in run]
    role0 = collections.Counter((t['goals'][k], k) for t in pre for k in range(4))
    out['runs_0_9_node_role'] = (min(role0.values()), max(role0.values()))
    return out


def main():
    ap = argparse.ArgumentParser(description='Design the shared, balanced ABCDbench task set.')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--minutes', type=float, default=30)
    ap.add_argument('--out', default='configs/taskset_v1.json')
    a = ap.parse_args()
    out = Path(a.out)
    assert not out.exists(), f'{out} exists: never overwritten; write a new version instead'
    taskset = design(a.seed, a.minutes)
    out.write_text(json.dumps(taskset, indent=1))
    print(json.dumps({'hash': digest(taskset), **balance_report(taskset)}, indent=1))


if __name__ == '__main__':
    main()
