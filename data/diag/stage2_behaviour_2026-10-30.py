"""Stage 2 (LOG 2026-10-30): why rewards per session sit below a random walk's 4.5. Per cell, over
the complete sessions logged so far: rewards per session and the share of sessions with none,
wall bumps per step, the share of a session's moves taken by its most frequent letter, distinct
cells visited, and rewards in sessions 1-5 against 11-20. Then the same numbers for a random walk
on the same tasks. Read-only.

    . sbatch/env.sh; python data/diag/stage2_behaviour_2026-10-30.py [data/stage2]
"""
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from abcdbench.analysis.load import load_run
from abcdbench.maze import move
from abcdbench.taskset import load as load_tasks


def session_stats(session):
    steps = session['steps']
    nodes = [session['start']] + [r['node'] for r in steps]
    letters = Counter(r['action'] for r in steps if r['action'])
    return {'rewards': sum(r['reward'] for r in steps),
            'bumps': np.mean([a == b for a, b in zip(nodes, nodes[1:])]),
            'top_letter': max(letters.values()) / len(steps) if letters else 1.0,
            'cells': len(set(nodes)),
            'session': session['session']}


def random_walk(n_runs=10, n_steps=75, seed=0):
    """Rewards per session of a uniform random walk on the first `n_runs` runs' tasks."""
    rng, out = np.random.default_rng(seed), []
    for run in load_tasks()['runs'][:n_runs]:
        for task in run:
            node, goals, k, rewards = task['start'], list(task['goals']), 0, 0
            for _ in range(n_steps):
                node = move(node, 'NESW'[rng.integers(4)])
                if node == goals[k]:
                    rewards, k = rewards + 1, (k + 1) % 4
            out.append(rewards)
    return np.mean(out)


root = Path(sys.argv[1] if len(sys.argv) > 1 else 'data/stage2')
print('| cell | sessions | rewards per session | sessions with none | wall bumps per step | '
      'top letter share | cells visited | rewards, sessions 1-5 → 11-20 |')
print('|---|---|---|---|---|---|---|---|')
for cell in sorted(root.iterdir()):
    stats = [session_stats(s) for run in sorted(cell.glob('run*'))
             for s in load_run(run)['sessions'] if s['complete']]
    if not stats:
        continue
    get = lambda k, f=lambda s: True: np.mean([s[k] for s in stats if f(s)])     # noqa: E731
    early, late = get('rewards', lambda s: s['session'] <= 5), \
        (get('rewards', lambda s: s['session'] > 10)
         if any(s['session'] > 10 for s in stats) else np.nan)
    print(f"| {cell.name} | {len(stats)} | {get('rewards'):.1f} | "
          f"{np.mean([s['rewards'] == 0 for s in stats]):.2f} | {get('bumps'):.2f} | "
          f"{get('top_letter'):.2f} | {get('cells'):.1f} | {early:.1f} → {late:.1f} |")
print(f'\nrandom walk on runs 0-9 tasks: {random_walk():.2f} rewards per session')
