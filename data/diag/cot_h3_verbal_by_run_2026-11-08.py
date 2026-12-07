"""Per-run verbal zero-shot differences for Qwen3 8B CoT H3, 5 Nov vs 8 Nov freeze (LOG 2026-11-08):
why the Wilcoxon p rose from 0.031 to 0.0625 once runs 4-9 completed.

    PYTHONPATH=src python data/diag/cot_h3_verbal_by_run_2026-11-08.py results/stage2_preliminary_2026-11-05.json results/stage2_preliminary_2026-11-08.json
"""
import sys

import numpy as np
from scipy.stats import wilcoxon

from abcdbench.plotting.prelim import load, sessions

for path in sys.argv[1:]:
    cells = load(path)[1]
    c = cells[('qwen3-8b', 'cot', 'H3', None)]
    by_run = {}
    for s in sessions(c):
        if s['verbal']:
            x = s['verbal']
            by_run.setdefault(s['run'], []).append((x['DA'], (x['CA'] + x['BA']) / 2))
    print(f'\n{path}\n| run | n | DA | mean(CA, BA) | diff |\n|---|---|---|---|---|')
    diffs = []
    for r in sorted(by_run):
        a = np.array(by_run[r])
        d = a[:, 0].mean() - a[:, 1].mean()
        diffs.append(d)
        print(f'| {r} | {len(a)} | {a[:, 0].mean():.2f} | {a[:, 1].mean():.2f} | {d:+.2f} |')
    w = wilcoxon(diffs)
    print(f'runs {len(diffs)}, nonzero {sum(d != 0 for d in diffs)}, positive {sum(d > 0 for d in diffs)}, '
          f'W = {w.statistic}, p = {w.pvalue:.4f}')
