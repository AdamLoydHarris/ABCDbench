# -*- coding: utf-8 -*-
"""
Created on Mon Nov 9 2026

@author: aharris

Cost of uncapped thinking runs (LOG 2026-11-09), for Adam's choice of runs per cell.

Thought lengths: the natural-length diagnostics (sbatch/diag_natural_length.py), which
re-answered logged Stage 2 requests with no cap at a 131,072 window. Where a call type or
block was not re-answered, the logged length is used, and only where the logged calls were
rarely cut (Qwen3-8B sessions 1-15 and its H1+hyp cell; recall probes everywhere). gpt-oss
high's prediction probes were not re-answered: their length is taken as the cell's rule-report
length (both are session questions answered after re-reading the history; logged predictions
were cut on 52-100%).

Call counts per run: the logged capped runs (1,500 moves, 20 rule reports, 20 recalls, one
prediction per reward). Speed: the diagnostic's own calls (one H100, a fixed number in
flight; a run makes one call at a time, so calls in flight = runs per GPU).

    python data/diag/uncapped_cost_2026-11-09.py            # counts are cached beside it
"""
# %%
import json
import sys
from pathlib import Path

import numpy as np

from abcdbench.runner import read_attempts

HERE = Path(__file__).parent
COUNTS = HERE / 'uncapped_cost_counts_2026-11-09.json'
NAT = HERE / 'natural_length_{key}_2026-11-09.jsonl'
LOGGED = {'gpt-oss-120b': ('data/stage2', 'gpt-oss-120b__high__*', range(5)),
          'qwen3-8b-yarn': ('data/stage2_cap16k', 'qwen3-8b__thinking__*', range(4))}
SAME_LOGGED = {'qwen3-8b-yarn2': 'qwen3-8b-yarn'}      # YaRN x2 check: the same logged runs
FREE_GPUS = 3            # 8 minus Adam's 5 other GPU jobs, squeue 2026-11-09 16:37 UTC
STEPS_PER_BLOCK = 375    # 5 sessions x 75 steps


def block(session):
    return (session - 1) // 5


def counts():
    """Per model and cell, from the logged capped runs: predictions per run, mean lengths and
    cut shares per call type (moves per block)."""
    if COUNTS.exists():
        return json.loads(COUNTS.read_text())
    out = {}
    for key, (root, pattern, runs) in LOGGED.items():
        for cell in sorted(Path(root).glob(pattern)):
            hint = cell.name.split('__')[2]
            acc = {'predictions': [], 'move': [[] for _ in range(4)], 'move_cut': [[] for _ in range(4)],
                   'predict': [], 'predict_cut': [], 'rule': [], 'rule_cut': [], 'recall': [],
                   'recall_cut': []}
            for run in sorted(cell.glob('run*')):
                if int(run.name[3:]) not in runs:
                    continue
                rs = read_attempts(run)
                steps = [r for r in rs if r['type'] == 'step']
                assert len(steps) == 1500, (run, len(steps))
                for r in steps:
                    acc['move'][block(r['session'])].append(r['n_reasoning'])
                    acc['move_cut'][block(r['session'])].append(r['truncated'])
                probes = [r for r in rs if r['type'] == 'probe']
                acc['predictions'].append(sum(r['kind'] == 'predict' for r in probes))
                for r in probes:
                    acc[r['kind']].append(r['n_reasoning'])
                    acc[r['kind'] + '_cut'].append(r['truncated'])
            m = lambda xs: float(np.mean(xs))                                # noqa: E731
            out.setdefault(key, {})[hint] = {
                'runs': len(acc['predictions']), 'predictions': m(acc['predictions']),
                'move': [m(b) for b in acc['move']], 'move_cut': [m(b) for b in acc['move_cut']],
                **{k: m(acc[k]) for k in ('predict', 'predict_cut', 'rule', 'rule_cut', 'recall',
                                          'recall_cut')}}
    COUNTS.write_text(json.dumps(out, indent=1))
    return out


def speed(rows):
    """Median tokens/s per call, and tokens/s summed over calls while all slots were busy."""
    per_call = float(np.median([r['n_reasoning'] / (r['t1'] - r['t0']) for r in rows]))
    t0, t1 = min(r['t0'] for r in rows), max(r['t1'] for r in rows)
    ts = np.arange(t0, t1, 60)
    busy = np.array([sum(r['t0'] <= t < r['t1'] for r in rows) for t in ts])
    k = int(busy.max())
    full = ts[busy == k]
    a, b = full[0], full[-1]
    tokens = sum(r['n_reasoning'] * max(0, min(r['t1'], b) - max(r['t0'], a)) / (r['t1'] - r['t0'])
                 for r in rows)
    return per_call, tokens / (b - a), k, float(np.mean(busy == k))


def cost(key, logged):
    rows = [json.loads(line) for line in NAT.with_name(NAT.name.format(key=key)).read_text().splitlines()]
    per_call, per_gpu, k, share = speed(rows)
    print(f'## {key}\n')
    print(f'Speed: {per_call:.0f} tokens/s per call, {per_gpu:.0f} per H100 with {k} in flight '
          f'({share:.0%} of minutes at {k}); {len(rows)} calls.\n')
    print('| cell | move tokens by block (s1-5, 6-10, 11-15, 16-20); * = logged | rule report | '
          'predictions per run x tokens | recall | M tokens per run (95% CI) | H100-h per run | '
          'days per run at this speed |')
    print('|---|---|---|---|---|---|---|---|')
    totals = {}
    for hint, lg in logged.items():
        mv = [[r['n_reasoning'] for r in rows if r['type'] == 'move' and r['cell'].split('__')[2] == hint
               and r['block'] == b] for b in range(4)]
        ru = [r['n_reasoning'] for r in rows if r['type'] == 'rule' and r['cell'].split('__')[2] == hint]
        means, var, cells = [], 0.0, []
        for b in range(4):
            if mv[b]:
                means.append(np.mean(mv[b]))
                var += STEPS_PER_BLOCK ** 2 * np.var(mv[b], ddof=1) / len(mv[b])
                cells.append(f'{means[-1] / 1e3:.1f}k')
            else:
                means.append(lg['move'][b])
                cells.append(f'{means[-1] / 1e3:.1f}k*')
        rule = np.mean(ru) if ru else lg['rule']
        pred = rule if ru else lg['predict']
        tokens = (STEPS_PER_BLOCK * sum(means) + 20 * rule + lg['predictions'] * pred
                  + 20 * lg['recall'])
        half = 1.96 * np.sqrt(var)
        h = tokens / per_gpu / 3600
        days = tokens / per_call / 86400
        totals[hint] = (h, half / per_gpu / 3600, days)
        print(f"| {hint} | {', '.join(cells)} | {rule / 1e3:.1f}k{'' if ru else '*'} | "
              f"{lg['predictions']:.0f} x {pred / 1e3:.1f}k{'' if ru else '*'} | {lg['recall'] / 1e3:.1f}k* | "
              f"{tokens / 1e6:.1f} ({(tokens - half) / 1e6:.1f}-{(tokens + half) / 1e6:.1f}) | "
              f"{h:.0f} | {days:.1f} |")
    print()
    print(f'| runs per cell | cells | H100-h (95% CI) | GPUs for one wave at {k} runs each | '
          f'waves on {FREE_GPUS} free GPUs | wall, days |')
    print('|---|---|---|---|---|---|')
    for n in (5, 10):
        for chosen in (sorted(totals), [c for c in sorted(totals) if c != 'H1+hyp']):
            h = n * sum(totals[c][0] for c in chosen)
            ci = n * np.sqrt(sum(totals[c][1] ** 2 for c in chosen))
            runs = n * len(chosen)
            waves = int(np.ceil(runs / (FREE_GPUS * k)))
            days = waves * max(totals[c][2] for c in chosen)
            print(f"| {n} | {', '.join(chosen)} | {h:,.0f} ({h - ci:,.0f}-{h + ci:,.0f}) | "
                  f"{int(np.ceil(runs / k))} | {waves} | ~{days:.0f} |")
    print()


def main():
    logged = counts()
    keys = sys.argv[1:] or [k for k in [*LOGGED, *SAME_LOGGED]
                            if NAT.with_name(NAT.name.format(key=k)).exists()]
    for key in keys:
        cost(key, logged[SAME_LOGGED.get(key, key)])


if __name__ == '__main__':
    main()
