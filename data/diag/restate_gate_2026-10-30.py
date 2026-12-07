"""RESTATE re-gate (LOG 2026-10-29, 2026-10-30): every model-mode with a complete RESTATE cell in
row and column, paired walk by walk (key[4:]) with the default prompts, as in
restate_paired_2026-10-29.py, which covered the 10 tested model-modes only. Per model-mode and
form: both rates with 95% Wilson intervals, the discordant walks (default only / RESTATE only),
McNemar's exact p, the 0.9 gate either way, and for CoT and thinking the mean reasoning tokens per
step and the share of steps cut at the cap. Then the gate counts. Read-only.

    . sbatch/env.sh; python data/diag/restate_gate_2026-10-30.py
"""
import os

from scipy.stats import binomtest

from abcdbench.analysis.stage1 import wilson
from abcdbench.config import load
from abcdbench.spatial import read_records

GATE = load()['spatial']['gate']
NEW = 'data/spatial_v3_restate'


def default(m, mode, form):
    for root in ('data/spatial_v2', 'data/spatial'):
        path = f'{root}/{m}__{mode}__rowcol__{form}.jsonl'
        if os.path.exists(path):
            return read_records(path)


def tokens(records):
    reads = [x for r in records for x in r['reads']]
    return (sum(x['n_reasoning'] for x in reads) / len(reads),
            sum(bool(x.get('truncated') or x.get('answer_cut')) for x in reads) / len(reads))


def paired(m, mode, form):
    a = {tuple(r['key'][4:]): r for r in default(m, mode, form)}
    b = {tuple(r['key'][4:]): r for r in read_records(f'{NEW}/{m}__{mode}__rowcol__{form}.jsonl')}
    assert a.keys() == b.keys(), (m, mode, form)
    only_a = sum(a[k]['success'] and not b[k]['success'] for k in a)
    only_b = sum(b[k]['success'] and not a[k]['success'] for k in a)
    p = binomtest(min(only_a, only_b), only_a + only_b).pvalue if only_a + only_b else 1.0
    rates = [sum(r['success'] for r in d.values()) / len(d) for d in (a, b)]
    cis = [wilson(sum(r['success'] for r in d.values()), len(d)) for d in (a, b)]
    return {'n': len(a), 'rates': rates, 'cis': cis, 'only': (only_a, only_b), 'p': p,
            'tokens': (tokens(a.values()), tokens(b.values()))}


models = load()['models']
cells = [(m, mode) for m in models for mode in models[m]['modes']
         if all(os.path.exists(f'{NEW}/{m}__{mode}__rowcol__{form}.jsonl')
                for form in ('closed', 'deep'))]
out = {(m, mode, form): paired(m, mode, form) for m, mode in cells for form in ('closed', 'deep')}

for form, name in (('closed', 'step by step, short context'), ('deep', 'deep')):
    n = out[cells[0] + (form,)]['n']
    print(f'\n{name}, n = {n} walks per model-mode\n')
    print('| model-mode | default, 95% CI | RESTATE, 95% CI | default only / RESTATE only | '
          'McNemar p | passes 0.9, default → RESTATE |')
    print('|---|---|---|---|---|---|')
    for m, mode in cells:
        o = out[m, mode, form]
        rates = [f'{r:.3f} [{lo:.3f}, {hi:.3f}]' for r, (lo, hi) in zip(o['rates'], o['cis'])]
        gate = ' → '.join('yes' if r >= GATE else 'no' for r in o['rates'])
        print(f"| {m} {mode} | {rates[0]} | {rates[1]} | {o['only'][0]} / {o['only'][1]} | "
              f"{o['p']:.2g} | {gate} |")

print('\nreasoning tokens per step and share of steps cut at the cap, CoT and thinking\n')
print('| model-mode | form | tokens, default → RESTATE | cut, default → RESTATE |')
print('|---|---|---|---|')
for m, mode in cells:
    if mode == 'action':
        continue
    for form in ('closed', 'deep'):
        (t0, c0), (t1, c1) = out[m, mode, form]['tokens']
        print(f'| {m} {mode} | {form} | {t0:.0f} → {t1:.0f} | {c0:.3f} → {c1:.3f} |')

print(f'\ngate counts over {len(cells)} model-modes\n')
print('| | default | RESTATE |\n|---|---|---|')
for label, test in (
        ('pass step by step (the gate)', lambda o, i: o['closed']['rates'][i] >= GATE),
        ('pass at depth', lambda o, i: o['deep']['rates'][i] >= GATE),
        ('pass both', lambda o, i: min(o['closed']['rates'][i], o['deep']['rates'][i]) >= GATE)):
    counts = [sum(test({f: out[m, mode, f] for f in ('closed', 'deep')}, i) for m, mode in cells)
              for i in (0, 1)]
    print(f'| {label} | {counts[0]} | {counts[1]} |')
sig = [(m, mode, f, out[m, mode, f]['only']) for m, mode in cells for f in ('closed', 'deep')
       if out[m, mode, f]['p'] < 0.05]
print(f'\nMcNemar p < 0.05 ({len(sig)} of {2 * len(cells)} cells, uncorrected): '
      + '; '.join(f'{m} {mode} {f} {a}/{b}' for m, mode, f, (a, b) in sig))
