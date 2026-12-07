# -*- coding: utf-8 -*-
"""
Created on Mon Nov 2 2026

@author: aharris

Stage 2, preliminary figure 3 (LOG 2026-11-02): the verbal zero-shot test. On the first trial of
a session, the predictions after the B, C and D rewards: P(says A after D) in the family hue,
against the premature returns P(says A after B or C) and the wrong known goals P(says B or C after
D), each the mean of its two controls, in grey (score.verbal_first_trial). Sessions count when
trial 1 is complete and all three predictions were made. The mouse paper's behavioural test needs 3
completed laps, which few Stage 2 sessions reach: the last column gives both counts. p is the
Wilcoxon signed-rank test across runs of DA against the mean of CA and BA, as pre-registered for
the behavioural test (runs with at least one counted session).

    python -m abcdbench.plotting.fig_verbal_zero_shot results/stage2_preliminary_2026-11-02.json
        [out folder]
"""
# %%
import sys

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt                                     # noqa: E402
import numpy as np                                                   # noqa: E402
import pandas as pd                                                  # noqa: E402
from matplotlib.lines import Line2D                                  # noqa: E402
from scipy.stats import wilcoxon                                     # noqa: E402

from abcdbench.plotting import style                                 # noqa: E402
from abcdbench.plotting.prelim import (ROWS, block_height, cell, hue, label_rows, load,  # noqa: E402
                                       runs_note, sessions, title_block)

ROW, FOOT, LEFT = 0.2, 0.5, 1.75                 # inches: row height, bottom and left margins
MIN_N = 10


def stats(c):
    ss = sessions(c)
    v = [s['verbal'] for s in ss if s['verbal']]
    by_run = {}
    for s in ss:
        if s['verbal']:
            x = s['verbal']
            by_run.setdefault(s['run'], []).append(x['DA'] - (x['CA'] + x['BA']) / 2)
    diffs = [np.mean(d) for d in by_run.values()]
    p = wilcoxon(diffs).pvalue if len(diffs) > 1 and any(diffs) else np.nan
    mean = (lambda f: np.mean([f(x) for x in v]) if v else np.nan)
    return {'sessions': len(ss), 'n': len(v), 'runs': len(diffs), 'DA': mean(lambda x: x['DA']),
            'return': mean(lambda x: (x['CA'] + x['BA']) / 2),
            'known': mean(lambda x: (x['DB'] + x['DC']) / 2),
            'eligible': sum(s['zero_shot_eligible'] for s in ss), 'p': p}


def figure(cells):
    style.setup()
    st = {(m, mode, h): stats(cell(cells, m, mode, h)) for m, mode, h in ROWS if h}
    told = [v['DA'] for k, v in st.items() if k[2] == 'H3' and v['n'] >= MIN_N]
    not_told = [v['DA'] for k, v in st.items() if k[2] != 'H3' and v['n'] >= MIN_N]
    title = (f'Told the rule, models say A after D on {min(told) * 100:.0f}-{max(told):.0%} of '
             f'first trials; otherwise at most {max(not_told):.0%}')
    subtitle = (f'First trial of each session: the share of predictions naming A after the D '
                f'reward, against A after the B or C reward (premature return) and B or C after '
                f'D (wrong known goal), each the mean of its two controls. Sessions count when '
                f'trial 1 is complete and all three predictions were made; groups under {MIN_N} '
                f'are not drawn. p: Wilcoxon across runs, DA against premature return; with 4 or '
                f'5 runs it cannot fall below 0.125 or 0.0625. {runs_note(cells)}')
    top = block_height(subtitle) + 0.15
    height = top + ROW * len(ROWS) + FOOT
    fig, (ax, col) = plt.subplots(1, 2, figsize=(style.FULL, height), sharey=True,
                                  gridspec_kw={'width_ratios': [1, 0.62], 'wspace': 0.04})
    fig.subplots_adjust(left=LEFT / style.FULL, right=0.99, top=1 - top / height,
                        bottom=FOOT / height)
    for i, (m, mode, h) in enumerate(ROWS):
        if h is None:
            continue
        v = st[m, mode, h]
        if v['n'] >= MIN_N:
            xs = [v['DA'], v['return'], v['known']]
            ax.plot([min(xs), max(xs)], [i, i], color=style.GRID, lw=1.5, zorder=2)
            ax.plot([v['return']], [i], ls='', marker='o', mfc=style.MUTED, mec=style.SURFACE,
                    zorder=3)
            ax.plot([v['known']], [i], ls='', marker='s', mfc=style.SURFACE, mec=style.MUTED,
                    mew=1.5, zorder=3)
            ax.plot([v['DA']], [i], ls='', marker=style.MARKER[mode], mfc=hue(m),
                    mec=style.SURFACE, zorder=4)
        p = '' if np.isnan(v['p']) else f"  p {v['p']:.2g}"
        col.text(0.03, i, f"{v['n']} · {v['eligible']} of {v['sessions']}{p}", va='center',
                 fontsize=7, color=style.INK_2)
    ax.set_xlim(-0.02, 1.02)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ['0', '0.25', '0.5', '0.75', '1'])
    ax.grid(axis='x')
    ax.grid(axis='y', visible=False)
    ax.spines['left'].set_visible(False)
    ax.set_xlabel('Share of first-trial predictions', fontsize=8)
    ax.tick_params(length=0)
    col.tick_params(length=0)
    label_rows(ax)
    col.set_title('Sessions: trial 1 · 3 laps of all complete', fontsize=7.5, loc='left',
                  color=style.INK_2, pad=4)
    col.set_xlim(0, 1)
    col.axis('off')
    handles = [Line2D([], [], ls='', marker='o', mfc=style.INK_2, mec=style.SURFACE,
                      label="Says A after D, in the model's colour"),
               Line2D([], [], ls='', marker='o', mfc=style.MUTED, mec=style.SURFACE,
                      label='Says A after B or C'),
               Line2D([], [], ls='', marker='s', mfc=style.SURFACE, mec=style.MUTED, mew=1.5,
                      label='Says B or C after D')]
    title_block(fig, height, title, subtitle, handles)
    twin = pd.DataFrame([{'model': m, 'mode': mode, 'hint': h, **v}
                         for (m, mode, h), v in st.items()])
    return fig, twin


def main():
    """Args: the frozen Stage 2 JSON, and optionally the output folder (default
    figures/preliminary)."""
    source = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else 'figures/preliminary'
    _, cells = load(source)
    fig, twin = figure(cells)
    caption = (f'Verbal zero-shot test, Stage 2. On the first trial of each session, the forked '
               f'prediction probes after the B, C and D rewards: P(says A after D) against the '
               f'mean of P(says A after C) and P(says A after B), and the mean of P(says B after '
               f'D) and P(says C after D) (score.verbal_first_trial). Sessions count when trial 1 '
               f'is complete and all three predictions were made; the last column gives that '
               f'count, then the sessions with 3 completed laps that the behavioural test of the '
               f'mouse paper needs, of all complete sessions. p: Wilcoxon signed-rank across '
               f'runs of the '
               f'per-run mean of DA minus the premature-return mean. {runs_note(cells)} '
               f'Source: {source}.')
    print(style.save(fig, 'stage2_verbal_zero_shot', table=twin, caption=caption, root=out))


if __name__ == '__main__':
    main()
