"""Adam (3 Dec): why does the random walk start high and dip like gpt-oss in the uncapped context
figure? That line is ONE seeded walk per task (stage2.reference, seed 0), 20 tasks per block on
runs 0-3. Here: the expected value per block (200 seeds per task), the seed-0 line as drawn, and
the oracle and rule-knower on the same tasks, so task difficulty and walk noise can be told apart.

    PYTHONPATH=src python data/diag/reference_by_block_2026-12-03.py
"""
import numpy as np

from abcdbench.analysis.stage2 import parts, reference
from abcdbench.agents import AGENTS
from abcdbench.task import play, reward_steps
from abcdbench.taskset import load

RUNS, SEEDS, BLOCKS = 4, 200, [(1, 5), (6, 10), (11, 15), (16, 20)]
tasks = load()['runs'][:RUNS]
drawn = reference(n_runs=RUNS)
walk_r = np.zeros((SEEDS, RUNS, 20))
walk_t = np.zeros((SEEDS, RUNS, 20))
for k in range(SEEDS):
    rng = np.random.default_rng(1000 + k)
    for i, run in enumerate(tasks):
        for j, t in enumerate(run):
            path = play(AGENTS['random_walk'](rng), tuple(t['goals']), t['start'], 75)['path']
            walk_r[k, i, j] = len(reward_steps(t['goals'], path))
            walk_t[k, i, j] = parts(t['goals'], path, None)['trial1_steps'] or 75
print('| block | random walk, as drawn (seed 0) | random walk, expected (200 seeds) | 95% band of one draw | '
      'steps to find all 4, expected | oracle | rule-knower (seed 0) |')
print('|---|---|---|---|---|---|---|')
for lo, hi in BLOCKS:
    sl = slice(lo - 1, hi)
    one = walk_r[:, :, sl].mean(axis=(1, 2))           # block mean of one draw, per seed
    print(f'| s{lo}-{hi} | {np.mean([r[sl] for r in drawn["random_walk"]]):.2f} | '
          f'{walk_r[:, :, sl].mean():.2f} | {np.percentile(one, 2.5):.2f}-{np.percentile(one, 97.5):.2f} | '
          f'{walk_t[:, :, sl].mean():.1f} | {np.mean([r[sl] for r in drawn["oracle"]]):.1f} | '
          f'{np.mean([r[sl] for r in drawn["rule_knower"]]):.1f} |')
