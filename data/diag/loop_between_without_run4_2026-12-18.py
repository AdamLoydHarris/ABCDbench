"""Between-run Spearman (share of untold reports stating the loop vs the run mean of each measure),
untold uncapped gpt-oss, with all 10 runs and without run 4 (which never states the loop), from the
table twin of figures/preliminary/2026-12-18_loop_report_between_v3.

    python data/diag/loop_between_without_run4_2026-12-18.py
"""
import pandas as pd
from scipy.stats import spearmanr

d = pd.read_csv('figures/preliminary/2026-12-18_loop_report_between_v3.csv')
for m, g in d.groupby('measure'):
    a = spearmanr(g.share_stating, g['mean'])
    b = g[g.run != 'run04']
    c = spearmanr(b.share_stating, b['mean'])
    print(f'{m:13s} 10 runs rho {a.statistic:+.2f} p {a.pvalue:.3f} | '
          f'without run 4 ({len(b)}) rho {c.statistic:+.2f} p {c.pvalue:.3f}')
