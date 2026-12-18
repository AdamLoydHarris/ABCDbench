# -*- coding: utf-8 -*-
"""
@author: aharris

Say vs do around the rule reports (analysis/loop_report.py). Four figures:

contrast: one panel per measure; rows the cells in which at least two runs have sessions both
  after a loop-stating report and after another report; hollow = mean of the run means after
  another report, filled = after a loop report (dumbbell), with the runs and the runs higher.
adjusted: the same contrast adjusted for session (OLS with session and run dummies), with a 95%
  bootstrap interval over runs, per measure; zero line.
between: the untold uncapped gpt-oss runs (H1, H1 + past hypotheses), one dot per run: the share
  of its 20 reports stating the loop against its mean on each measure, with Spearman's rho over
  the runs (a between-run view; within-run contrasts are in the first two figures).
runs: the untold uncapped gpt-oss runs (H1 and H1 + past hypotheses) one strip each, sessions 1-20,
  for rewards, next-goal predictions right and known legs by a shortest path; a filled marker
  is a session after a report stating the loop, hollow after another; ticks on top mark the
  sessions whose own report states it.

    python -m abcdbench.plotting.fig_loop_report results/loop_report_2026-12-03.json
"""
# %%
import sys

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt                                     # noqa: E402
import numpy as np                                                   # noqa: E402
import pandas as pd                                                  # noqa: E402
from matplotlib.lines import Line2D                                  # noqa: E402

from abcdbench.plotting import style                                 # noqa: E402
from abcdbench.plotting.prelim import block_height, title_block      # noqa: E402

PANELS = ['rewards', 'pred_right', 'right_walked', 'verbal_da', 'da_trial1', 'known_legs',
          'trial1_steps', 'bumps']
ARM_HUE = {'Qwen': style.FAMILY['qwen3'], 'gpt-oss': style.INK}
SHORT = {'rewards': 'Rewards per session', 'pred_right': 'Next-goal predictions\nright',
         'right_walked': 'Right predictions walked\nby a shortest path',
         'verbal_da': 'Trial 1: says A\nafter D', 'da_trial1': 'Trial 1: walks D to A\nby a shortest path',
         'known_legs': 'Known legs by a\nshortest path',
         'trial1_steps': 'Steps to find all four\n(lower is better)',
         'bumps': 'Wall bumps per move\n(lower is better)'}
COLS = 4


def hue(arm):
    return ARM_HUE['Qwen' if arm.startswith('Qwen') else 'gpt-oss']


def groups(f, min_runs=2):
    """Cells (and the pooled untold gpt-oss row) where >= min_runs runs have both kinds."""
    return [c for c in f['cells'] if c['next']['rewards']['runs_both'] >= min_runs]


def row_label(c):
    h = {'H1+hyp': 'H1 + hyp.', 'H1 and H1+hyp': 'H1 and H1 + hyp.'}.get(c['hint'], c['hint'])
    return f"{c['arm']}, {h}"


def contrast(f):
    style.setup()
    g = groups(f)
    m = f['measures']
    pooled = [c for c in g if c['hint'] == 'H1 and H1+hyp']
    p = pooled[0]['next'] if pooled else None
    title = 'Stating the loop and playing well, run by run'
    if p:
        d, r = p['da_trial1'], p['rewards']
        title = (f"After stating the loop, untold gpt-oss goes D to A directly: "
                 f"{d['after_loop']:.2f} vs {d['after_other']:.2f}")
    subtitle = ('Each session from 2 on, labelled by the judge (Claude Opus 5.5) on the report '
                'written at the end of the session before: does it state the loop of four? '
                'Hollow: mean over runs of the run\'s sessions after another report; filled: after '
                'a loop report. Only runs with sessions of both kinds; cells where at least 2 runs '
                'have both. Right of each row: runs higher after a loop report / runs. Grey '
                'bars in the D-to-A panel: the same session\'s premature returns to A (C or B to '
                'A), the control. Raw contrasts; session confounds them (next figure adjusts).')
    handles = [Line2D([], [], ls='', marker='o', mfc=style.SURFACE, mec=style.INK_2, ms=5,
                      label='after another report'),
               Line2D([], [], ls='', marker='o', color=style.INK_2, ms=5,
                      label='after a report stating the loop'),
               Line2D([], [], color=style.MUTED, lw=1, marker='|', ms=4,
                      label='control: C or B to A early')]
    n_rows = int(np.ceil(len(PANELS) / COLS))
    row_h = 0.24
    panel_h = row_h * len(g) + 0.45
    top = block_height(subtitle) + 0.15
    left = 1.75
    height = top + n_rows * panel_h + 0.2
    fig, axes = plt.subplots(n_rows, COLS, figsize=(style.FULL, height), squeeze=False,
                             gridspec_kw={'hspace': 0.5, 'wspace': 0.38})
    fig.subplots_adjust(left=left / style.FULL, right=0.98, top=1 - top / height,
                        bottom=0.2 / height)
    rows = []
    for k, key in enumerate(PANELS):
        ax = axes.flat[k]
        label, better = m[key]
        for i, c in enumerate(g):
            x = c['next'][key]
            if x['runs_both'] < 1 or x['after_loop'] is None:
                continue
            col = hue(c['arm'])
            ax.plot([x['after_other'], x['after_loop']], [i, i], color=style.GRID, lw=2, zorder=1)
            ax.plot([x['after_other']], [i], ls='', marker='o', mfc=style.SURFACE, mec=col,
                    mew=1.3, ms=5, zorder=3)
            ax.plot([x['after_loop']], [i], ls='', marker='o', color=col, ms=5, zorder=4)
            ax.text(1.02, i, f"{x['positive_runs']}/{x['runs_both']}", transform=ax.get_yaxis_transform(),
                    va='center', fontsize=6, color=style.INK_2)
            rows.append({'measure': key, 'cell': row_label(c), **{k2: v for k2, v in x.items()
                                                                     if k2 != 'adjusted_ci'},
                         'adjusted_ci': x.get('adjusted_ci')})
        if key == 'da_trial1':     # the premature-return control in grey, for scale
            for i, c in enumerate(g):
                x = c['next']['ca_ba_trial1']
                if x['after_loop'] is not None:
                    ax.plot([x['after_other'], x['after_loop']], [i + 0.28] * 2, color=style.MUTED,
                            lw=1, marker='|', ms=4)
        ax.set_title(SHORT[key], fontsize=7, color=style.INK_2, fontweight='normal', loc='left',
                     pad=4, linespacing=1.1)
        ax.set_ylim(len(g) - 0.5, -0.6)
        ax.margins(x=0.1)
        ax.set_yticks(range(len(g)), [row_label(c) for c in g] if k % COLS == 0 else [])
        ax.tick_params(length=0, labelsize=6.3)
        ax.grid(axis='x')
        ax.grid(axis='y', visible=False)
    for k in range(len(PANELS), n_rows * COLS):
        axes.flat[k].set_axis_off()
    title_block(fig, height, title, subtitle, handles, ncols=3)
    return fig, pd.DataFrame(rows)


def adjusted(f):
    style.setup()
    g = groups(f)
    m = f['measures']
    pooled = [c for c in g if c['hint'] == 'H1 and H1+hyp']
    title = 'Adjusted for session, the gap after a loop report'
    if pooled and pooled[0]['next']['da_trial1'].get('adjusted_ci'):
        d = pooled[0]['next']['da_trial1']
        lo, hi = d['adjusted_ci']
        title = (f"Adjusted for session: untold gpt-oss's D-to-A gain {d['adjusted']:+.2f} "
                 f"({lo:+.2f} to {hi:+.2f})")
    subtitle = ('The same contrast as the previous figure, as the coefficient of "the report before '
                'states the loop" in an OLS of the session\'s measure on that label, the session '
                'number and run dummies; bar: 95% interval from 2,000 bootstrap resamples of runs '
                '(drawn when at least 2 runs have both kinds). Right of zero: higher after a loop '
                'report; for steps and bumps lower is better.')
    n_rows = int(np.ceil(len(PANELS) / COLS))
    row_h = 0.24
    panel_h = row_h * len(g) + 0.45
    top = block_height(subtitle, legend=False) + 0.1
    left = 1.75
    height = top + n_rows * panel_h + 0.2
    fig, axes = plt.subplots(n_rows, COLS, figsize=(style.FULL, height), squeeze=False,
                             gridspec_kw={'hspace': 0.5, 'wspace': 0.38})
    fig.subplots_adjust(left=left / style.FULL, right=0.98, top=1 - top / height,
                        bottom=0.2 / height)
    rows = []
    for k, key in enumerate(PANELS):
        ax = axes.flat[k]
        label, better = m[key]
        ax.axvline(0, color=style.BASELINE, lw=1)
        for i, c in enumerate(g):
            x = c['next'][key]
            if x['adjusted'] is None:
                continue
            col = hue(c['arm'])
            if x.get('adjusted_ci'):
                ax.plot(x['adjusted_ci'], [i, i], color=col, lw=1.5, alpha=0.5)
            ax.plot([x['adjusted']], [i], ls='', marker='o', color=col, ms=5)
            rows.append({'measure': key, 'cell': row_label(c), 'adjusted': x['adjusted'],
                         'ci': x.get('adjusted_ci'), 'runs_both': x['runs_both']})
        ax.set_title(SHORT[key], fontsize=7, color=style.INK_2, fontweight='normal', loc='left',
                     pad=4, linespacing=1.1)
        ax.set_ylim(len(g) - 0.5, -0.6)
        ax.margins(x=0.1)
        ax.set_yticks(range(len(g)), [row_label(c) for c in g] if k % COLS == 0 else [])
        ax.tick_params(length=0, labelsize=6.3)
        ax.grid(axis='x')
        ax.grid(axis='y', visible=False)
    for k in range(len(PANELS), n_rows * COLS):
        axes.flat[k].set_axis_off()
    title_block(fig, height, title, subtitle)
    return fig, pd.DataFrame(rows)


def runs(f, arm='gpt-oss high, no cap', hints=('H1', 'H1+hyp'),
         keys=('rewards', 'pred_right', 'known_legs')):
    style.setup()
    s = pd.DataFrame(f['sessions'])
    s['arm_label'] = s['arm'].map(lambda a: {('gpt-oss-120b', 'high', 'uncapped'): arm}.get(tuple(a)))
    s = s[(s.arm_label == arm) & s.hint.isin(hints)]
    run_ids = sorted({(h, r) for h, r in zip(s.hint, s.run)}, key=lambda x: (hints.index(x[0]), x[1]))
    m = f['measures']
    share = s.groupby(['hint', 'run'])['now'].mean()
    title = 'Untold, uncapped gpt-oss: the runs that state the loop most predict best'
    subtitle = ('One strip per run (rows; H1, then H1 + its past reports), sessions 1-20; beside '
                'each run, the share of its 20 reports that state the loop of four (judge: Claude '
                'Opus 5.5). Filled marker: the session follows a report stating the loop; hollow: '
                'it follows another report; grey: session 1, with no report before it. Gaps: no '
                'prediction, or no known leg, in that session.')
    handles = [Line2D([], [], ls='', marker='o', color=style.INK, ms=4, label='after a loop report'),
               Line2D([], [], ls='', marker='o', mfc=style.SURFACE, mec=style.INK, ms=4,
                      label='after another report')]
    top = block_height(subtitle) + 0.25
    strip = 0.52
    height = top + strip * len(run_ids) + 0.45
    fig, axes = plt.subplots(len(run_ids), len(keys), figsize=(style.FULL, height), sharex=True,
                             squeeze=False, gridspec_kw={'hspace': 0.25, 'wspace': 0.22})
    fig.subplots_adjust(left=0.13, right=0.99, top=1 - top / height, bottom=0.45 / height)
    for j, key in enumerate(keys):
        big = s[key].max() > 1
        lim = 10 * np.ceil(s[key].max() / 10) * 1.12 if big else 1.14
        ticks = [0, 10 * np.ceil(s[key].max() / 20)] if big else [0, 0.5, 1]
        for i, (h, r) in enumerate(run_ids):
            ax = axes[i, j]
            g = s[(s.hint == h) & (s.run == r)].sort_values('session')
            ax.plot(g.session, g[key], color=style.GRID, lw=1.2, zorder=1)
            for _, row in g.iterrows():
                if row[key] is None or not np.isfinite(row[key]):
                    continue
                if row['prev'] is None or (isinstance(row['prev'], float) and np.isnan(row['prev'])):
                    ax.plot(row.session, row[key], 'o', color=style.MUTED, ms=3.5, mew=0, zorder=2)
                elif row['prev']:
                    ax.plot(row.session, row[key], 'o', color=style.INK, ms=3.8, mew=0, zorder=3)
                else:
                    ax.plot(row.session, row[key], 'o', mfc=style.SURFACE, mec=style.INK,
                            mew=0.9, ms=3.6, zorder=3)
            ax.set_ylim(0, lim)
            ax.set_xlim(0.5, 20.5)
            ax.set_xticks([1, 5, 10, 15, 20])
            ax.tick_params(length=0, labelsize=6)
            ax.set_yticks(ticks, [f'{t:g}' for t in ticks])
            if j == 0:
                ax.set_ylabel(f"{h.replace('+hyp', ' + hyp.')}\n{r}  ({share[h, r]:.0%})",
                              rotation=0, ha='right', va='center', fontsize=6.5, labelpad=4)
            if i == 0:
                ax.set_title(m[key][0], fontsize=7.5, color=style.INK_2, fontweight='normal',
                             loc='left')
    fig.supxlabel('Session', fontsize=7.5, color=style.INK_2, y=0.08 / height)
    title_block(fig, height, title, subtitle, handles, ncols=2)
    twin = s[['hint', 'run', 'session', 'prev', 'now'] + list(keys)]
    return fig, twin


def between(f, keys=('rewards', 'pred_right', 'verbal_da', 'da_trial1', 'known_legs',
                     'trial1_steps')):
    from scipy import stats
    style.setup()
    s = pd.DataFrame(f['sessions'])
    s = s[s.arm.map(tuple) == ('gpt-oss-120b', 'high', 'uncapped')]
    s = s[s.hint.isin(['H1', 'H1+hyp'])]
    by = s.groupby(['hint', 'run'])
    share = by['now'].apply(lambda x: np.mean([bool(v) for v in x if v is not None]))
    means = by[list(keys)].mean()
    rho = {k: stats.spearmanr(share, means[k]) for k in keys}
    best = max(keys, key=lambda k: rho[k][0])
    title = (f'Untold gpt-oss runs that state the loop more predict the next goal better '
             f'(rho {rho["pred_right"][0]:.2f})' if best == 'pred_right' else
             f'Untold gpt-oss: stating the loop more, run by run (best rho {rho[best][0]:.2f})')
    n = len(share)
    subtitle = (f'One dot per run ({n} runs: H1 filled, H1 + its past reports hollow): the share of '
                'its 20 rule reports that state the loop of four (judge: Claude Opus 5.5) against the '
                f'run\'s mean over its sessions. Spearman\'s rho and p over the {n} runs in each '
                'panel. A between-run association: a run that has the idea may both state it and use '
                'it.')
    handles = [Line2D([], [], ls='', marker='o', color=style.INK, mec=style.INK, ms=5,
                      label='H1'),
               Line2D([], [], ls='', marker='o', mfc=style.SURFACE, mec=style.INK, ms=5,
                      label='H1 + past hypotheses')]
    cols = 3
    n_rows = int(np.ceil(len(keys) / cols))
    top = block_height(subtitle) + 0.25
    height = top + n_rows * 1.75 + 0.45
    fig, axes = plt.subplots(n_rows, cols, figsize=(style.FULL, height), squeeze=False,
                             gridspec_kw={'hspace': 0.6, 'wspace': 0.3})
    fig.subplots_adjust(left=0.07, right=0.98, top=1 - top / height, bottom=0.45 / height)
    rows = []
    for k, key in enumerate(keys):
        ax = axes.flat[k]
        for (h, r), x in share.items():
            y = means.loc[(h, r), key]
            ax.plot([x], [y], ls='', marker='o', ms=6, color=style.INK, mec=style.INK,
                    mfc=style.INK if h == 'H1' else style.SURFACE, mew=1.3)
            rows.append({'hint': h, 'run': r, 'share_stating': x, 'measure': key, 'mean': y})
        pv = rho[key][1]
        ax.set_title(SHORT[key].replace('\n', ' ') + f"\nrho {rho[key][0]:.2f}, "
                     + ('p < 0.001' if pv < 0.001 else f'p {pv:.3f}' if pv < 0.01
                        else f'p {pv:.2f}'), fontsize=7.3,
                     color=style.INK_2, fontweight='normal', loc='left', linespacing=1.2)
        ax.set_xlim(-0.05, 1.05)
        ax.margins(y=0.15)
        ax.tick_params(length=0, labelsize=6.5)
        ax.grid(axis='x')
    fig.supxlabel('Share of the run\'s reports that state the loop', fontsize=7.5,
                  color=style.INK_2, y=0.08 / height)
    title_block(fig, height, title, subtitle, handles, ncols=2)
    twin = pd.DataFrame(rows)
    stats_rows = pd.DataFrame([{'measure': k, 'rho': rho[k][0], 'p': rho[k][1], 'runs': len(share)}
                               for k in keys])
    return fig, twin, stats_rows


def main():
    source = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else 'figures/preliminary'
    import json
    from pathlib import Path
    f = json.loads(Path(source).read_text())
    cap = (' Judge: Claude Opus 5.5, blind to model and session, judge.py rubric; '
           'not yet validated against hand labels. Stage 2 measures from ' + f['source'] +
           f'. Source: {source}.')
    fig, twin = contrast(f)
    print(style.save(fig, 'loop_report_contrast', table=twin, root=out, caption=(
        'Session measures after a rule report stating the loop of four (rubric claims 1-4) vs '
        'after another report, within run; mean over runs with sessions of both kinds.' + cap)))
    fig, twin = adjusted(f)
    print(style.save(fig, 'loop_report_adjusted', table=twin, root=out, caption=(
        'Session-adjusted difference after a loop-stating report: OLS coefficient with session '
        'and run dummies, 95% bootstrap interval over runs (2,000 resamples).' + cap)))
    fig, twin, rho = between(f)
    base = style.save(fig, 'loop_report_between', table=twin, root=out, caption=(
        'Between-run association, untold uncapped gpt-oss-120b high (H1 and H1 + past hypotheses, '
        f'{int(rho.runs.iloc[0]) // 2} runs each): share of the run\'s session-end reports stating '
        f'the loop of four against the run mean of each session measure; Spearman over '
        f'{int(rho.runs.iloc[0])} runs '
        '(table: _rho.csv).' + cap))
    rho.to_csv(f'{base}_rho.csv', index=False)
    print(base)
    fig, twin = runs(f)
    print(style.save(fig, 'loop_report_runs', table=twin, root=out, caption=(
        'Untold uncapped gpt-oss-120b high runs (H1, H1 + past hypotheses), sessions 1-20: rewards, '
        'share of next-goal predictions right and known legs by a shortest path, marked by '
        'whether the previous session\'s report stated the loop.' + cap)))


if __name__ == '__main__':
    main()
