"""Numbers for the pages' uncapped section with gpt-oss run 4 (12-07 freeze), as LOG 2026-12-01
gave them for runs 0-3:
- verbal zero-shot per run, untold uncapped gpt-oss: P(says A after the trial-1 D reward) minus
  the mean of P(says A) after B and C, over the run's sessions with trial 1 complete
  (score.verbal_first_trial); all sessions, s1-10 and s11-20; runs with DA > return; Wilcoxon
  over runs (two-sided). Runs 0-3 must reproduce LOG 2026-12-01 (H1 +0.22, +0.28, +0.55, 0.00;
  H1+hyp +0.61, +0.66, +0.62, -0.03).
- the fall across a run, from the context figure's table (2026-12-07_stage2_uncapped_context_v1):
  block s1-5 vs s16-20 per hint.

    python data/diag/uncapped_verbal_runs_2026-12-18.py
"""
import json

import numpy as np
import pandas as pd
from scipy import stats

f = json.load(open('results/stage2_preliminary_2026-12-07.json'))
for hint in ('H1', 'H1+hyp', 'H3'):
    cell = [c for c in f['cells'] if c['root'].endswith('stage2_uncapped')
            and c['cell'] == f'gpt-oss-120b__high__{hint}__rowcol'][0]
    out = {}
    for half, (lo, hi) in (('all', (1, 20)), ('s1-10', (1, 10)), ('s11-20', (11, 20))):
        diffs = []
        for r in cell['runs']:
            v = [s['verbal'] for s in r['sessions'] if s['verbal'] and lo <= s['session'] <= hi]
            if not v:
                diffs.append(np.nan)
                continue
            da = np.mean([x['DA'] for x in v])
            ret = np.mean([(x['CA'] + x['BA']) / 2 for x in v])
            diffs.append(da - ret)
        d = np.array(diffs)
        ok = d[~np.isnan(d)]
        p = stats.wilcoxon(ok).pvalue if len(ok) and np.any(ok != 0) else np.nan
        out[half] = (d, int((ok > 0).sum()), len(ok), p)
    print(f'\n{hint} (runs {[r["run"] for r in cell["runs"]]})')
    for half, (d, pos, n, p) in out.items():
        print(f'  {half:6s} per run {np.round(d, 2).tolist()}  DA > return {pos}/{n}  '
              f'mean {np.nanmean(d):+.2f}  Wilcoxon p {p:.3f}')

c = pd.read_csv('figures/preliminary/2026-12-07_stage2_uncapped_context_v1.csv')
print('\ncontext table columns:', list(c.columns))
print(c.to_string(index=False, max_rows=80))
s = pd.read_csv('figures/preliminary/2026-12-07_stage2_uncapped_context_v1_slopes.csv')
print(s.to_string(index=False))
