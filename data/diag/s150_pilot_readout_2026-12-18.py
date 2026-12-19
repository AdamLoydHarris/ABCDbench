# -*- coding: utf-8 -*-
"""
@author: aharris

The 150-step pilot (gpt-oss-120b low, H1 / H1 + hypotheses / H3, runs 0-1, 20 sessions x 150
steps; plan 2026-12-18) against the same runs at 75 steps (same tasks, Stage 2 freeze), per hint:
sessions finding all four, median steps to the 4th when found, zero-shot-eligible sessions
(trial 1 + >= 3 laps), rewards per session and per 75 steps (first and second half of a 150-step
session), the random walk on the same tasks at each length, prompt length, and GPU-hours per run.

    python data/diag/s150_pilot_readout_2026-12-18.py results/stage2_s150_<date>.json \
        results/stage2_preliminary_2026-12-07.json data/stage2_s150 <pilot job id>
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, 'src')
from abcdbench.analysis.load import load_run            # noqa: E402
from abcdbench.task import reward_steps                 # noqa: E402

RUNS = ('run00', 'run01')
HINTS = ('H1', 'H1+hyp', 'H3')


def cell(freeze, hint):
    [c] = [c for c in freeze['cells'] if c['model'] == 'gpt-oss-120b' and c['mode'] == 'low'
           and c['hint'] == hint]
    return c


def summary(c, n_steps):
    ss = [s for r in c['runs'] if r['run'] in RUNS for s in r['sessions']]
    found = [s['trial1_steps'] for s in ss if s['trial1_steps'] is not None]
    return {'sessions': len(ss), 'found_all_4': len(found) / len(ss),
            'median_steps_to_4th': float(np.median(found)) if found else None,
            'eligible': sum(s['zero_shot_eligible'] for s in ss),
            'rewards': float(np.mean([s['rewards'] for s in ss])),
            'rewards_per_75': float(np.mean([s['rewards'] for s in ss])) * 75 / n_steps,
            'prompt_len_s20': float(np.mean([s['prompt_len'] for s in ss if s['session'] == 20])),
            'thought': float(np.mean([s['thought'] for s in ss]))}


def halves(root, hint):
    """Rewards in steps 1-75 and 76-150 of each complete 150-step session, from the raw logs."""
    first, second = [], []
    for run in RUNS:
        for s in load_run(Path(root) / f'gpt-oss-120b__low__{hint}__rowcol' / run)['sessions']:
            if s['complete']:
                t = [step for step, _ in reward_steps(s['goals'], s['path'])]
                first.append(sum(x <= 75 for x in t))
                second.append(sum(x > 75 for x in t))
    return float(np.mean(first)), float(np.mean(second))


def walk(freeze_ref, n_steps):
    """The random walk on runs 0-1's tasks: rewards per session and the share finding all four."""
    rw = freeze_ref['reference']['random_walk'][:2]
    parts = freeze_ref['reference_parts']['random_walk'][:2]
    return {'rewards': float(np.mean(rw)),
            'found_all_4': float(np.mean([p['trial1_steps'] is not None for r in parts for p in r])),
            'n_steps': n_steps}


def gpu_hours(job):
    out = subprocess.run(['sacct', '-n', '-X', '--duplicates', '-j', str(job), '-o',
                          'ElapsedRaw,AllocTRES%80'], capture_output=True, text=True).stdout
    total = 0.0
    for line in out.splitlines():
        secs, tres = line.split(None, 1) if len(line.split()) > 1 else (line, '')
        n = int(tres.split('gres/gpu=')[1].split(',')[0]) if 'gres/gpu=' in tres else 0
        total += int(secs) * n / 3600
    return total


def main():
    pilot_path, base_path, root, job = sys.argv[1:5]
    pilot, base = json.loads(Path(pilot_path).read_text()), json.loads(Path(base_path).read_text())
    ref150 = pilot['reference_steps']['150']
    print(f'pilot {pilot_path}; 75-step runs 0-1 from {base_path}\n')
    print('| hint | steps | sessions | found all 4 | median steps to 4th | eligible | rewards | '
          'per 75 steps (1st / 2nd half) | prompt s20 | thought |')
    print('|---|---|---|---|---|---|---|---|---|---|')
    for hint in HINTS:
        for label, freeze, n in (('75', base, 75), ('150', pilot, 150)):
            c = cell(freeze, hint)
            assert c.get('n_steps', 75) == n, (hint, n)
            m = summary(c, n)
            half = ' / '.join(f'{x:.1f}' for x in halves(root, hint)) if n == 150 else '-'
            med = '-' if m['median_steps_to_4th'] is None else f"{m['median_steps_to_4th']:.0f}"
            print(f"| {hint} | {label} | {m['sessions']} | {m['found_all_4']:.2f} | {med} | "
                  f"{m['eligible']} | {m['rewards']:.1f} | {m['rewards_per_75']:.1f} ({half}) | "
                  f"{m['prompt_len_s20'] / 1000:.1f}k | {m['thought']:.0f} |")
    print('\nrandom walk on runs 0-1 tasks:', walk(base, 75), walk(ref150, 150))
    print(f'\nGPU-h, pilot job {job}: {gpu_hours(job):.1f} (6 runs)')


if __name__ == '__main__':
    main()
