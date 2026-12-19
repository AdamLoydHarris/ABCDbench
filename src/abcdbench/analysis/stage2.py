# -*- coding: utf-8 -*-
"""
@author: aharris

Stage 2 preliminary results: one frozen JSON for the figures that need no judge.
Per cell, run and complete session: rewards, the verbal first-trial row, the belief rows, the
recall row, and the moves cut at the thinking cap with the wall bumps on cut and finished moves.
Reference agents (random walk, rule-knower, oracle) play runs 0-9's tasks.

- gpt-oss high: runs 0-4 only (runs 5-9 are partial).
- Qwen3-8B thinking at 8,192 (data/stage2) is kept with cap 8192 for the budget figure; every
  other figure reads the 16,384 runs (data/stage2_cap16k).
- A cell with fewer complete runs than planned is marked partial.
- Uncapped cells (data/stage2_uncapped; header config_hash '...-uncapped') get cap 'uncapped',
  their window and YaRN factor, and RUNS_UNCAPPED runs per model. Every session row also carries
  the parts of its reward count (prompt and thought tokens, loops, steps to find all four
  locations, known legs, arrivals on last session's goals), and the random walk's parts on the
  same tasks are frozen beside it.
- Longer sessions (runner --steps N; header config_hash '...-steps<N>', 2026-12-18): the cell
  carries n_steps and reads RUNS_STEPS[N] runs, and the reference agents are also played at N
  steps per session ('reference_steps', keyed by N). Neither key is written when every cell has
  the default 75 steps, so a 75-step freeze is unchanged.

    python -m abcdbench.analysis.stage2 data/stage2 data/stage2_cap16k
        results/stage2_preliminary_2026-11-02.json
    python -m abcdbench.analysis.stage2 data/stage2 data/stage2_cap16k data/stage2_uncapped
        results/stage2_preliminary_2026-12-01.json
"""
# %%
import json
import re
import sys
from pathlib import Path

import numpy as np

from abcdbench.agents import AGENTS
from abcdbench.analysis.load import load_run
from abcdbench.analysis.measures import (first_da, is_loop, known_excess, known_leg_rate,
                                         prev_goal_visits,
                                         recall_row, trial1_steps)
from abcdbench.maze import move
from abcdbench.score import belief_consistency, first_trial, verbal_first_trial
from abcdbench.task import play, reward_steps
from abcdbench.taskset import load as load_tasks

RUNS = {'high': 5, 'thinking': 4}                # planned runs read per cell; 10 otherwise
RUNS_UNCAPPED = {'gpt-oss-120b': 5, 'qwen3-8b': 4}   # runs read per uncapped cell: 0-4 and 0-3
WINDOW = {'gpt-oss-120b': 131072, 'qwen3-8b': 65536}   # uncapped job args (docs/stage2_uncapped_*)
RUNS_STEPS = {150: 2}          # runs read per longer-session cell: the 150-step pilot, runs 0-1
STEPS = 75                     # protocol.n_steps of every run before 2026-12-18
REFERENCE = ('random_walk', 'rule_knower', 'oracle')


def n_steps_of(config_hash):
    """Steps per session of a run: '-steps<N>' in its config_hash (runner --steps), else 75."""
    m = re.search(r'-steps(\d+)', config_hash)
    return int(m[1]) if m else STEPS


def parts(goals, path, prev_goals):
    """The parts of a session's reward count, for any agent's path."""
    n_known, excess = known_excess(goals, path)
    return {'trial1_steps': trial1_steps(goals, path), 'known_legs': known_leg_rate(goals, path),
            'n_known': n_known, 'known_excess': excess,
            'prev_goal_visits': prev_goal_visits(goals, prev_goals, path),
            'arrivals': sum(path[t] != path[t - 1] for t in range(1, len(path))),
            **{f'{k}_trial1': v for k, v in first_da(goals, path).items()}}


def session_row(s, min_laps=3, prev_goals=None):
    """One complete session; moves are split by whether the thinking was cut at the cap."""
    nodes = [s['start']] + [r['node'] for r in s['steps']]
    bump = [r['action'] is not None and move(a, r['action']) == a
            for a, r in zip(nodes, s['steps'])]
    cut = [bool(r['truncated']) for r in s['steps']]
    events = reward_steps(s['goals'], s['path'])
    ft = first_trial(s['goals'], s['path'], min_laps)
    return {'session': s['session'], 'rewards': len(events),
            'zero_shot_eligible': ft['included'],
            'first_trial': ft,                    # behavioural zero-shot scores
            'verbal': verbal_first_trial(s['goals'], s['path'], s['predictions']),
            'belief': belief_consistency(s['goals'], s['path'], s['predictions']),
            'recall': recall_row(s) if s['recall'] else None,
            'steps': len(cut), 'cut': sum(cut),
            'bumps_cut': sum(b for b, c in zip(bump, cut) if c),
            'bumps_finished': sum(b for b, c in zip(bump, cut) if not c),
            'prompt_len': float(np.mean([r['prompt_len'] for r in s['steps']])),
            'thought': float(np.mean([r.get('n_reasoning') or 0 for r in s['steps']])),
            'loops': sum(bool(r['truncated']) and is_loop(r.get('thought')) for r in s['steps']),
            **parts(s['goals'], s['path'], prev_goals)}


def first_header(run_dir):
    first = sorted(run_dir.glob('attempt_*.jsonl'), key=lambda p: int(p.stem.split('_')[1]))[0]
    with open(first) as f:
        return json.loads(f.readline())


def cell_rows(cell):
    model, mode, hint, fmt = cell.name.split('__')
    paths = sorted(cell.glob('run*'))
    config = first_header(paths[0])['config_hash']
    uncapped = 'uncapped' in config
    n_steps = n_steps_of(config)
    planned = (RUNS_STEPS[n_steps] if n_steps != STEPS else
               RUNS_UNCAPPED[model] if uncapped else RUNS.get(mode, 10))
    if uncapped:
        cap = 'uncapped'
    else:
        cap = 8192 if mode == 'thinking' and 'cap16k' not in str(cell) else \
            16384 if mode == 'thinking' else 8192 if mode == 'high' else None
    runs = []
    for path in paths[:planned]:
        loaded, prev, sessions = load_run(path)['sessions'], None, []
        for s in loaded:
            if s['complete']:
                sessions.append(session_row(s, prev_goals=prev))
            prev = s['goals']
        runs.append({'run': path.name, 'sessions': sessions})
    complete = sum(len(r['sessions']) == 20 for r in runs)
    yarn = config.split('-yarn')[1] if '-yarn' in config else None
    return {'cell': cell.name, 'root': str(cell.parent), 'model': model, 'mode': mode,
            'hint': hint, 'format': fmt, 'cap': cap, 'config_hash': config,
            'window': WINDOW.get(model) if uncapped else None,
            'yarn': (float(yarn) if yarn else 4.0) if '-yarn' in config else None,
            'runs_planned': planned, 'runs_complete': complete, 'partial': complete < planned,
            **({'n_steps': n_steps} if n_steps != STEPS else {}), 'runs': runs}


def reference(n_runs=10, n_steps=75, seed=0, with_parts=False, agents=None):
    """Rewards per session of each reference agent on runs 0..n_runs-1's tasks; with_parts, the
    random walk's parts of each session (parts()) instead (or those of `agents`)."""
    out = {}
    for name in agents or (('random_walk',) if with_parts else REFERENCE):
        rng = np.random.default_rng(seed)
        out[name] = []
        for run in load_tasks()['runs'][:n_runs]:
            rows, prev = [], None
            for t in run:
                path = play(AGENTS[name](rng), tuple(t['goals']), t['start'], n_steps)['path']
                rows.append(parts(t['goals'], path, prev) if with_parts
                            else len(reward_steps(t['goals'], path)))
                prev = t['goals']
            out[name].append(rows)
    return out


def reference_expected(n_runs=10, n_steps=75, seeds=200):
    """The random walk's EXPECTED rewards and parts per session (mean over `seeds` walks per task).
    One seeded walk per task (`reference`) is noisy: its block means of 20 tasks swing by about
    +-0.9 rewards, which can draw a spurious early-high, late-low trend in the context figure."""
    keys = ('rewards', 'trial1_steps', 'known_legs', 'stale')
    acc = np.full((seeds, n_runs, 20, len(keys)), np.nan)
    for k in range(seeds):
        rng = np.random.default_rng(10_000 + k)
        for i, run in enumerate(load_tasks()['runs'][:n_runs]):
            prev = None
            for j, t in enumerate(run):
                path = play(AGENTS['random_walk'](rng), tuple(t['goals']), t['start'], n_steps)['path']
                q = parts(t['goals'], path, prev)
                stale = (q['prev_goal_visits'] / q['arrivals']
                         if q['prev_goal_visits'] is not None and q['arrivals'] else np.nan)
                acc[k, i, j] = (len(reward_steps(t['goals'], path)), q['trial1_steps'] or n_steps,
                                np.nan if q['known_legs'] is None else q['known_legs'], stale)
                prev = t['goals']
    with np.errstate(all='ignore'):
        mean = np.nanmean(acc, axis=0)
    return {'seeds': seeds, **{key: mean[:, :, m].tolist() for m, key in enumerate(keys)}}


def plain(x):
    if isinstance(x, float) and not np.isfinite(x):
        return None                    # JSON has no NaN: serialize non-finite floats as null
    if isinstance(x, np.floating) and not np.isfinite(x):
        return None
    if isinstance(x, dict):
        return {str(k): plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    if isinstance(x, np.generic):
        return x.item()
    return x


def main():
    """Args: the run folders, then the output JSON (never overwritten)."""
    *roots, path = sys.argv[1:]
    path = Path(path)
    assert not path.exists(), f'{path} exists: write a new version'
    cells = [cell_rows(c) for root in roots for c in sorted(Path(root).iterdir()) if c.is_dir()]
    longer = sorted({c['n_steps'] for c in cells if 'n_steps' in c})
    extra = {'reference_steps': {str(n): {
        'reference': reference(n_steps=n), 'reference_parts': reference(n_steps=n, with_parts=True),
        'reference_parts_all': reference(n_steps=n, with_parts=True, agents=REFERENCE),
        'reference_expected': reference_expected(n_steps=n)} for n in longer}} if longer else {}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(plain({'roots': roots, 'reference': reference(),
                                      'reference_parts': reference(with_parts=True),
                                      'reference_parts_all': reference(with_parts=True,
                                                                       agents=REFERENCE),
                                      'reference_expected': reference_expected(),
                                      **extra, 'cells': cells}), allow_nan=False))
    for c in cells:
        print(f"{c['root']}/{c['cell']}: {c['runs_complete']} of {c['runs_planned']} runs complete"
              + (' (partial)' if c['partial'] else ''))
    print(f'-> {path}')


if __name__ == '__main__':
    main()
