# -*- coding: utf-8 -*-
"""
@author: aharris

Stating the loop vs playing it: decomposes the gap between stating the rule and collecting
rewards. A session's rewards need two things the stated rule does not supply: finding this
session's four cells (search) and walking the loop once they are found (execution). Three panels
per row, from the loop-report JSON (analysis/loop_report.py):
  share of the cell's reports that state the loop (Claude judge);
  steps to find all four cells (75 when never), against the expected random walk and a
  rule-knower on the same tasks;
  execution: rewards after the 4th as a share of what a perfect loop fits into the steps left.
Rows: gpt-oss high without a cap (H1, H1 + past reports, H3 early and late) and its capped twin.
Mean over runs of the run's mean, 95% CI over runs (t).

    python -m abcdbench.plotting.fig_search_execution results/loop_report_2026-12-03_v2.json
"""
# %%
import sys

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt                                     # noqa: E402
import numpy as np                                                   # noqa: E402
import pandas as pd                                                  # noqa: E402

from abcdbench.analysis.measures import ci95_half                   # noqa: E402
from abcdbench.plotting import style                                 # noqa: E402
from abcdbench.plotting.prelim import block_height, title_block      # noqa: E402

OSS = ['gpt-oss-120b', 'high']
ROWS = [('uncapped', 'H1', (1, 20), 'No cap · H1'),
        ('uncapped', 'H1+hyp', (1, 20), 'No cap · H1 + past reports'),
        ('uncapped', 'H3', (1, 5), 'No cap · H3, sessions 1-5'),
        ('uncapped', 'H3', (16, 20), 'No cap · H3, sessions 16-20'),
        (8192, 'H1', (1, 20), 'Cap 8,192 · H1'),
        (8192, 'H1+hyp', (1, 20), 'Cap 8,192 · H1 + past reports'),
        (8192, 'H3', (1, 20), 'Cap 8,192 · H3')]


def per_run(sessions, cap, hint, block, key):
    runs = {}
    for s in sessions:
        if s['arm'] != OSS + [cap] or s['hint'] != hint or not block[0] <= s['session'] <= block[1]:
            continue
        v = s[key]
        if key == 'found':
            v = v or 75
        if key == 'now':
            v = None if v is None else float(v)
        if v is not None:
            runs.setdefault(s['run'], []).append(v)
    return [float(np.mean(v)) for v in runs.values()]


def figure(f):
    style.setup()
    s = f['sessions']
    data = {r: {k: per_run(s, *r[:3], k) for k in ('now', 'found', 'execution')} for r in ROWS}
    runs = sorted({int(x['run'][3:]) for x in s
                   if x['arm'][:2] == OSS and x['arm'][2] in {r[0] for r in ROWS}})
    walk = f['reference']['random_walk_found_expected']        # per run of the task set
    walk = float(np.mean(np.array(walk, float)[runs])) if walk else np.nan
    rk = float(np.mean(f['reference']['rule_knower_found'])) if f['reference']['rule_knower_found'] \
        else np.nan
    h1 = data[ROWS[0]]
    title = (f"Untold gpt-oss states the loop in {np.mean(h1['now']):.0%} of reports, yet "
             f"plays {np.mean(h1['execution']):.0%} of one")
    subtitle = (f'gpt-oss-120b high effort, runs {runs[0]}-{runs[-1]}, capped and without a cap. '
                'Left: share of the '
                "row's rule reports that state the loop of four (Claude judge). Middle: steps to "
                f'find all four of the session\'s cells (75 if never); dotted: a random walk '
                f'(expected, {walk:.0f}), dashed: a rule-knower that searches systematically '
                f'({rk:.0f}). Right: rewards after the fourth as a share of what a perfect loop fits '
                'into the steps left. Mean over runs of each run\'s mean, 95% CI over runs (t).')
    top = block_height(subtitle, legend=False) + 0.25
    row_h, left = 0.34, 1.95
    height = top + row_h * len(ROWS) + 0.55
    fig, axes = plt.subplots(1, 3, figsize=(style.FULL, height), sharey=True,
                             gridspec_kw={'wspace': 0.12})
    fig.subplots_adjust(left=left / style.FULL, right=0.98, top=1 - top / height,
                        bottom=0.55 / height)
    spec = [('now', 'States the loop\n(share of reports)', (0, 1.05)),
            ('found', 'Steps to find all four\n(lower is better)', (0, 78)),
            ('execution', 'Execution once found\n(share of a perfect loop)', (0, 1.1))]
    rows = []
    for j, (key, label, lim) in enumerate(spec):
        ax = axes[j]
        for i, r in enumerate(ROWS):
            v = data[r][key]
            if not v:
                continue
            m, h = np.mean(v), ci95_half(v)
            col = style.INK if r[0] == 'uncapped' else style.MUTED
            if np.isfinite(h):
                ax.plot([m - h, m + h], [i, i], color=col, lw=1.6, alpha=0.35,
                        solid_capstyle='round')
            ax.plot([m], [i], 'o', color=col, mec=style.SURFACE, ms=7, zorder=3)
            ax.text(m, i - 0.3, f'{m:.2f}' if key != 'found' else f'{m:.0f}', ha='center',
                    va='bottom', fontsize=6.3, color=style.INK_2)
            rows.append({'row': r[3], 'measure': key, 'mean': m, 'ci_half': h, 'runs': len(v)})
        if key == 'found':
            ax.axvline(walk, color=style.MUTED, ls=(0, (1, 2)), lw=1)
            ax.axvline(rk, color=style.MUTED, ls=(0, (4, 2)), lw=1)
            ax.text(walk, len(ROWS) + 0.05, 'random walk', ha='center', va='top', fontsize=6,
                    color=style.MUTED)
            ax.text(rk, len(ROWS) + 0.05, 'rule-knower', ha='center', va='top', fontsize=6,
                    color=style.MUTED)
        if key == 'execution':
            ax.axvline(1, color=style.BASELINE, lw=1)
        ax.set_xlim(*lim)
        ax.set_title(label, fontsize=7.5, color=style.INK_2, fontweight='normal', loc='left')
        ax.tick_params(length=0, labelsize=6.5)
        ax.grid(axis='x')
        ax.grid(axis='y', visible=False)
    axes[0].set_ylim(len(ROWS) + 0.45, -0.7)
    axes[0].set_yticks(range(len(ROWS)), [r[3] for r in ROWS])
    title_block(fig, height, title, subtitle)
    return fig, pd.DataFrame(rows)


def main():
    import json
    from pathlib import Path
    source = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else 'figures/preliminary'
    f = json.loads(Path(source).read_text())
    fig, twin = figure(f)
    print(twin.to_string(index=False))
    caption = ('Why stating the loop does not make gpt-oss-120b high play well. Search: the step of '
               'the 4th reward (all four cells found; 75 if never). Execution: (rewards - 4) / '
               '(ideal - 4), ideal = 4 + the loop legs a perfect agent fits into the steps left after '
               'the 4th reward (task-set distances), on sessions that found all four. Random walk: '
               'expected over 200 walks per task (the runs drawn); rule-knower: the scripted agent that '
               'knows the loop and searches systematically (runs 0-9). Loop statements: Claude '
               f'judge, rubric claims 1-4. Source: {source}.')
    print(style.save(fig, 'loop_search_execution', table=twin, caption=caption, root=out))


if __name__ == '__main__':
    main()
