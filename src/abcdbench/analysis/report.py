# -*- coding: utf-8 -*-
"""
Created on Mon Oct 26 2026

@author: aharris

Measurement table for a set of runs (smoke, preliminary): one row per cell, numbers that size the
sweep and catch serving problems.

    python -m abcdbench.analysis.report data/smoke
"""
# %%
import sys
from pathlib import Path

import numpy as np

from abcdbench.analysis.load import load_run


def run_stats(run):
    steps = [r for s in run['sessions'] for r in s['steps']]
    if not steps:
        return None
    prompt = np.array([r['prompt_len'] for r in steps])
    cached = np.array([r['cached'] or 0 for r in steps])
    reasoning = np.array([r['n_reasoning'] for r in steps])
    probes = [p for s in run['sessions'] for p in [*([s['rule']] if s['rule'] else []),
                                                    *([s['recall']] if s['recall'] else [])]]
    preds = [c for s in run['sessions'] for c in s['predictions'].values()]
    later = np.arange(len(steps)) > 0                    # the first request cannot hit the cache
    return {
        'steps': len(steps),
        'prompt_end': int(prompt[-1]),
        'tokens_per_step': (prompt[-1] - prompt[0]) / max(1, len(steps) - 1),
        'reasoning_mean': reasoning.mean(), 'reasoning_p95': np.percentile(reasoning, 95),
        'capped': np.mean([r['truncated'] for r in steps]),
        'cache_hit': (cached[later] / prompt[later]).mean() if later.any() else np.nan,
        'off_format': np.mean([r['off_format'] for r in steps if r['off_format'] is not None])
        if any(r['off_format'] is not None for r in steps) else np.nan,
        'no_move': np.mean([r['action'] is None for r in steps]),
        'rewards_per_session': np.mean([sum(r['reward'] for r in s['steps'])
                                        for s in run['sessions'] if s['steps']]),
        'predictions_parsed': np.mean([c is not None for c in preds]) if preds else np.nan,
        'probe_reasoning': np.mean([p['n_reasoning'] for p in probes]) if probes else np.nan}


def table(root):
    rows = []
    for cell in sorted(p for p in Path(root).iterdir() if p.is_dir()):
        stats = [s for s in (run_stats(load_run(r)) for r in sorted(cell.glob('run*'))) if s]
        if stats:
            rows.append((cell.name, {k: np.mean([s[k] for s in stats]) for k in stats[0]}))
    return rows


def main():
    rows = table(sys.argv[1] if len(sys.argv) > 1 else 'data/smoke')
    cols = [('steps', '{:.0f}'), ('prompt_end', '{:.0f}'), ('tokens_per_step', '{:.1f}'),
            ('reasoning_mean', '{:.0f}'), ('reasoning_p95', '{:.0f}'), ('capped', '{:.2f}'),
            ('cache_hit', '{:.3f}'), ('off_format', '{:.3f}'), ('no_move', '{:.2f}'),
            ('rewards_per_session', '{:.1f}'), ('predictions_parsed', '{:.2f}'),
            ('probe_reasoning', '{:.0f}')]
    print('| cell | ' + ' | '.join(c for c, _ in cols) + ' |')
    print('|---|' + '---|' * len(cols))
    for name, s in rows:
        print(f'| {name} | ' + ' | '.join(f.format(s[c]) for c, f in cols) + ' |')


if __name__ == '__main__':
    main()
