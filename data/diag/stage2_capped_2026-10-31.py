"""Stage 2 (LOG 2026-10-31): moves on steps cut at the thinking cap against steps that finished,
per thinking cell: the share cut, wall bumps per step, the probability mass on bumping letters,
the share of moves taken by the most frequent letter, and rewards per step; then the share cut
and rewards per session in blocks of 5 sessions; then the cache hit and the step rate over the
last 6 hours per cell. Read-only.

    . sbatch/env.sh; python data/diag/stage2_capped_2026-10-31.py data/stage2 data/stage2_cap16k
"""
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

from abcdbench.analysis.load import load_run
from abcdbench.maze import move


def steps_of(cell):
    """Every logged step of the cell's runs, with the node it was taken from."""
    out, runs = [], sorted(cell.glob('run*'))
    for path in runs:
        for s in load_run(path)['sessions']:
            node = s['start']
            for r in s['steps']:
                out.append({**r, 'run': path.name, 'from': node})
                node = r['node']
    return out


def moves(steps):
    if not steps:
        return dict(n=0, bump=np.nan, bump_mass=np.nan, top=np.nan, reward=np.nan)
    bump = [r['action'] is not None and move(r['from'], r['action']) == r['from'] for r in steps]
    mass = [sum(p for a, p in (r['probs'] or {}).items() if move(r['from'], a) == r['from'])
            for r in steps]
    letters = Counter(r['action'] for r in steps if r['action'])
    return dict(n=len(steps), bump=np.mean(bump), bump_mass=np.mean(mass),
                top=max(letters.values()) / len(steps) if letters else np.nan,
                reward=np.mean([r['reward'] for r in steps]))


print('| cell | steps | share cut | wall bumps, cut / finished | bump mass, cut / finished | '
      'top letter share, cut / finished | rewards per step, cut / finished |')
print('|---|---|---|---|---|---|---|')
cells = [c for root in sys.argv[1:] for c in sorted(Path(root).iterdir())
         if c.is_dir() and ('thinking' in c.name or 'high' in c.name)]
data = {c: steps_of(c) for c in cells}
for c, steps in data.items():
    cut, done = (moves([r for r in steps if r['truncated'] == t]) for t in (True, False))
    print(f"| {c.parent.name}/{c.name} | {len(steps)} | {cut['n'] / len(steps):.2f} | "
          f"{cut['bump']:.2f} / {done['bump']:.2f} | {cut['bump_mass']:.2f} / {done['bump_mass']:.2f} | "
          f"{cut['top']:.2f} / {done['top']:.2f} | {cut['reward']:.3f} / {done['reward']:.3f} |")

print('\nshare cut and rewards per 75 steps, by session block (steps logged)\n')
print('| cell | sessions 1-5 | 6-10 | 11-15 | 16-20 |')
print('|---|---|---|---|---|')
for c, steps in data.items():
    blocks = []
    for lo in (1, 6, 11, 16):
        b = [r for r in steps if lo <= r['session'] < lo + 5]
        blocks.append(f"{np.mean([r['truncated'] for r in b]):.2f}, "
                      f"{75 * np.mean([r['reward'] for r in b]):.1f} (n = {len(b)})" if b else '-')
    print(f"| {c.parent.name}/{c.name} | " + ' | '.join(blocks) + ' |')

print('\ncache hit per run (steps after the first) and steps per hour over the last 6 h\n')
print('| cell | cache hit, runs min / median / max | steps in the last 6 h, per hour |')
print('|---|---|---|')
now = time.time()
for c, steps in data.items():
    hits = []
    for run in sorted({r['run'] for r in steps}):
        rs = [r for r in steps if r['run'] == run][1:]
        if rs:
            hits.append(np.mean([(r['cached'] or 0) / r['prompt_len'] for r in rs]))
    recent = sum(now - r['time'] < 6 * 3600 for r in steps)
    print(f"| {c.parent.name}/{c.name} | {min(hits):.3f} / {np.median(hits):.3f} / {max(hits):.3f} | "
          f"{recent / 6:.0f} |")
