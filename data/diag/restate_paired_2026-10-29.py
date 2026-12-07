"""RESTATE test (LOG 2026-10-29), paired: the same start-goal walks (key[4:]) under the default
prompts and under RESTATE. Per model-mode and form: both rates with 95% Wilson intervals, the
discordant walks (default only / RESTATE only) and McNemar's exact p, and the mean reasoning
tokens per step with the share of steps cut at the cap. Read-only.

    . sbatch/env.sh; python data/diag/restate_paired_2026-10-29.py
"""
import os

from scipy.stats import binomtest

from abcdbench.analysis.stage1 import wilson
from abcdbench.spatial import read_records

CELLS = [('qwen3-8b', ['action', 'cot', 'thinking']), ('qwen3-14b', ['action', 'cot', 'thinking']),
         ('gpt-oss-120b', ['low', 'high']), ('gemma3-27b', ['action', 'cot'])]


def default(m, mode, form):
    for root in ('data/spatial_v2', 'data/spatial'):
        path = f'{root}/{m}__{mode}__rowcol__{form}.jsonl'
        if os.path.exists(path):
            return read_records(path)


def tokens(records):
    reads = [x for r in records for x in r['reads']]
    return (sum(x['n_reasoning'] for x in reads) / len(reads),
            sum(bool(x.get('truncated') or x.get('answer_cut')) for x in reads) / len(reads))


print('| model-mode | form | default, 95% CI | RESTATE, 95% CI | default only / RESTATE only | '
      'McNemar p | reasoning tokens per step, default → RESTATE | cut at cap |')
print('|---|---|---|---|---|---|---|---|')
for m, modes in CELLS:
    for mode in modes:
        for form in ('closed', 'deep'):
            a = {tuple(r['key'][4:]): r for r in default(m, mode, form)}
            b = {tuple(r['key'][4:]): r for r in
                 read_records(f'data/spatial_v3_restate/{m}__{mode}__rowcol__{form}.jsonl')}
            assert a.keys() == b.keys(), (m, mode, form)
            only_a = sum(a[k]['success'] and not b[k]['success'] for k in a)
            only_b = sum(b[k]['success'] and not a[k]['success'] for k in a)
            p = binomtest(min(only_a, only_b), only_a + only_b).pvalue if only_a + only_b else 1.0
            cells = []
            for d in (a, b):
                k, n = sum(r['success'] for r in d.values()), len(d)
                lo, hi = wilson(k, n)
                cells.append(f'{k / n:.3f} [{lo:.3f}, {hi:.3f}]')
            (t0, c0), (t1, c1) = tokens(a.values()), tokens(b.values())
            reasoning = f'{t0:.0f} → {t1:.0f}' if mode != 'action' else ''
            cut = f'{c0:.3f} → {c1:.3f}' if mode != 'action' else ''
            print(f"| {m} {mode} | {'step by step' if form == 'closed' else 'deep'} | "
                  f"{cells[0]} | {cells[1]} | {only_a} / {only_b} | {p:.2g} | {reasoning} | "
                  f"{cut} |")
