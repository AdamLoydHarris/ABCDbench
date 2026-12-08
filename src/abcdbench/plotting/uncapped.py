# -*- coding: utf-8 -*-
"""
@author: aharris

Shared pieces of the uncapped-thinking figures: each
uncapped cell paired with its capped twin on the same runs (gpt-oss-120b high at 8,192 from
data/stage2, Qwen3-8B thinking at 16,384 from data/stage2_cap16k), per-run means, and the
runs-higher count. Reads the frozen JSON of analysis/stage2.py through prelim.load.
"""
# %%
import numpy as np

from abcdbench.plotting.prelim import cell, sessions

ARMS = [('gpt-oss-120b', 'high'), ('qwen3-8b', 'thinking')]
CAP = {'gpt-oss-120b': 8192, 'qwen3-8b': 16384}
SHORT = {'gpt-oss-120b': 'gpt-oss', 'qwen3-8b': 'Qwen3 8B'}
UNCAPPED_LABEL = {'gpt-oss-120b': 'uncapped, 131k window',
                  'qwen3-8b': 'uncapped, 65k window (YaRN x2)'}


def restrict(c, names):
    """The cell with only the runs in `names`."""
    return {**c, 'runs': [r for r in c['runs'] if r['run'] in names]} if c else None


def pair(cells, model, mode, hint):
    """(uncapped cell, capped twin on the same runs); the run names both hold."""
    unc = cell(cells, model, mode, hint, cap='uncapped')
    cap = cell(cells, model, mode, hint, cap=CAP[model])
    names = {r['run'] for r in unc['runs']} & {r['run'] for r in cap['runs']}
    return restrict(unc, names), restrict(cap, names)


def per_run(c, value):
    """{run: mean of value(session) over the run's sessions, skipping None}."""
    out = {}
    for r in c['runs']:
        v = [x for x in (value(s) for s in r['sessions']) if x is not None]
        if v:
            out[r['run']] = float(np.mean(v))
    return out


def runs_higher(unc, cap, value):
    """(runs where the uncapped mean is higher, runs compared)."""
    a, b = per_run(unc, value), per_run(cap, value)
    common = sorted(set(a) & set(b))
    return sum(a[k] > b[k] for k in common), len(common)


def run_names(cells, arms=ARMS):
    """'runs a-b' over the uncapped cells of `arms`, or per model when their runs differ."""
    spans = []
    for arm in arms:
        names = sorted(r['run'] for r in cell(cells, *arm, 'H3', cap='uncapped')['runs'])
        spans.append((arm[0], f"{int(names[0][3:])}-{int(names[-1][3:])}"))
    if len({s for _, s in spans}) == 1:
        return f'runs {spans[0][1]}'
    return 'runs ' + ' and '.join(f'{s} for {SHORT[m]}' for m, s in spans)


def mean_of(c, value):
    v = [x for x in (value(s) for s in sessions(c)) if x is not None]
    return float(np.mean(v)) if v else np.nan, len(v)
