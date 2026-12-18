"""Pooled verbal zero-shot shares for uncapped gpt-oss (12-07 freeze), runs 0-3 against 0-4, to
update the pages' "says A after D" numbers (record brief item 3 gave 84% uncapped H3, runs 0-3;
the Stage 2 verbal caption gave untold 0.38 / 0.55 against about 0.10).
P(DA) = share of sessions with trial 1 complete whose prediction after the trial-1 D reward names A;
P(return) = the mean of the same after B and C (score.verbal_first_trial), pooled over sessions.

    python data/diag/uncapped_verbal_pooled_2026-12-18.py
"""
import json

import numpy as np

f = json.load(open('results/stage2_preliminary_2026-12-07.json'))
for hint in ('H1', 'H1+hyp', 'H3'):
    cell = [c for c in f['cells'] if c['root'].endswith('stage2_uncapped')
            and c['cell'] == f'gpt-oss-120b__high__{hint}__rowcol'][0]
    for runs in (('run00', 'run01', 'run02', 'run03'), ('run00', 'run01', 'run02', 'run03', 'run04')):
        v = [s['verbal'] for r in cell['runs'] if r['run'] in runs for s in r['sessions'] if s['verbal']]
        da = np.mean([x['DA'] for x in v])
        ret = np.mean([(x['CA'] + x['BA']) / 2 for x in v])
        print(f'{hint:7s} runs 0-{len(runs) - 1}: n {len(v):3d}  P(A after D) {da:.3f}  '
              f'P(A after B, C) {ret:.3f}  diff {da - ret:+.3f}')
