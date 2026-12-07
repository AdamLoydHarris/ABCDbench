# -*- coding: utf-8 -*-
"""
Created on Mon Nov 2 2026

@author: aharris

Stage 2, preliminary figure 6c (LOG 2026-11-02): say vs do without the judge. After each reward
the model predicts the cell of the next reward. Left: the share of predictions that name the true
next goal, with a 95% Wilson interval; a model that names one of the other 8 cells at random is
right 1 time in 8. Right: how often the next moves reach the predicted cell by a shortest path,
for right predictions (family hue) and wrong ones (grey); a prediction of the cell just rewarded
is met whatever the agent does and is left out (score.belief_consistency, 2026-11-02). Groups of
fewer than 10 predictions are not drawn; the last column gives the counts and Fisher's exact p.

    python -m abcdbench.plotting.fig_say_do results/stage2_preliminary_2026-11-02.json [out folder]
"""
# %%
import sys

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt                                     # noqa: E402
import numpy as np                                                   # noqa: E402
import pandas as pd                                                  # noqa: E402
from matplotlib.lines import Line2D                                  # noqa: E402
from scipy.stats import fisher_exact                                 # noqa: E402

from abcdbench.analysis.stage1 import wilson                         # noqa: E402
from abcdbench.plotting import style                                 # noqa: E402
from abcdbench.plotting.prelim import (HINT_ROW, ROWS, block_height, cell, hue, label,  # noqa: E402
                                       label_rows, load, runs_note, sessions, title_block)

ROW, FOOT, LEFT = 0.2, 0.5, 1.75                 # inches: row height, bottom and left margins
MIN_N = 10


def stats(c):
    rows = [r for s in sessions(c) for r in s['belief']]
    tested = [r for r in rows if r['consistent'] is not None]
    right = [r['consistent'] for r in tested if r['correct']]
    wrong = [r['consistent'] for r in tested if not r['correct']]
    k = sum(r['correct'] for r in rows)
    p = (fisher_exact([[sum(right), len(right) - sum(right)], [sum(wrong), len(wrong) - sum(wrong)]])[1]
         if right and wrong else np.nan)
    return {'n': len(rows), 'accuracy': k / len(rows) if rows else np.nan,
            'ci': wilson(k, len(rows)) if rows else (np.nan, np.nan),
            'here': np.mean([r['here'] for r in rows]) if rows else np.nan,
            'n_right': len(right), 'right': np.mean(right) if right else np.nan,
            'n_wrong': len(wrong), 'wrong': np.mean(wrong) if wrong else np.nan, 'p': p}


def figure(cells):
    style.setup()
    st = {(m, mode, h): stats(cell(cells, m, mode, h)) for m, mode, h in ROWS if h}
    follow = [k for k, v in st.items() if min(v['n_right'], v['n_wrong']) >= MIN_N
              and v['right'] > v['wrong'] and v['p'] < 0.05]
    if {(m, h) for m, _, h in follow} == {('gpt-oss-120b', 'H3')}:
        title = 'Only gpt-oss told the rule walks to right predictions more than to wrong ones'
    elif follow:
        title = (f'Right predictions guide the next moves more than wrong ones in {len(follow)} '
                 f'of {len(st)} cells')
    else:
        title = 'No cell walks to its right predictions more often than to its wrong ones'
    subtitle = (f'After every reward the model names the cell where it expects the next one. '
                f'Left: share naming the true next goal, 95% Wilson interval; dashed, 1 in 8 '
                f'(a random pick among the other cells). Right: share of predictions reached next '
                f'by a shortest path, for right and wrong predictions; predictions of the cell '
                f'just rewarded are left out, and groups under {MIN_N} are not drawn. '
                f'{runs_note(cells)}')
    top = block_height(subtitle) + 0.15
    height = top + ROW * len(ROWS) + FOOT
    fig, (ax, bx, col) = plt.subplots(1, 3, figsize=(style.FULL, height), sharey=True,
                                      gridspec_kw={'width_ratios': [1, 1, 0.42], 'wspace': 0.08})
    fig.subplots_adjust(left=LEFT / style.FULL, right=0.99, top=1 - top / height,
                        bottom=FOOT / height)
    for i, (m, mode, h) in enumerate(ROWS):
        if h is None:
            continue
        v, c, marker = st[m, mode, h], hue(m), style.MARKER[mode]
        if v['n']:
            ax.plot(v['ci'], [i, i], color=c, lw=1, alpha=0.6, solid_capstyle='butt')
            ax.plot([v['accuracy']], [i], ls='', marker=marker, mfc=c, mec=style.SURFACE)
        drawn = [(x, colour) for x, n, colour in ((v['right'], v['n_right'], c),
                                                  (v['wrong'], v['n_wrong'], style.MUTED))
                 if n >= MIN_N]
        if len(drawn) == 2:
            bx.plot([drawn[0][0], drawn[1][0]], [i, i], color=style.GRID, lw=1.5, zorder=2)
        for x, colour in drawn:
            bx.plot([x], [i], ls='', marker=marker, mfc=colour, mec=style.SURFACE,
                    zorder=3 if colour == style.MUTED else 4)
        p = f"  p {v['p']:.2g}" if len(drawn) == 2 else ''
        col.text(0.04, i, f"{v['n_right']} / {v['n_wrong']}{p}", va='center', fontsize=7,
                 color=style.INK_2)
    ax.axvline(1 / 8, color=style.MUTED, lw=0.75, ls=(0, (4, 3)), zorder=1)
    for a, xlabel in ((ax, 'Predictions naming the next goal'),
                      (bx, 'Predictions reached by a shortest path')):
        a.set_xlim(-0.02, 1.02)
        a.set_xticks([0, 0.25, 0.5, 0.75, 1], ['0', '0.25', '0.5', '0.75', '1'])
        a.grid(axis='x')
        a.grid(axis='y', visible=False)
        a.spines['left'].set_visible(False)
        a.set_xlabel(xlabel, fontsize=8)
        a.tick_params(length=0)
    label_rows(ax)
    col.set_title('n right / wrong', fontsize=7.5, loc='left', color=style.INK_2, pad=4)
    col.set_xlim(0, 1)
    col.axis('off')
    handles = [Line2D([], [], ls='', marker='o', mfc=style.INK_2, mec=style.SURFACE,
                      label="Right prediction, in the model's colour"),
               Line2D([], [], ls='', marker='o', mfc=style.MUTED, mec=style.SURFACE,
                      label='Wrong prediction')]
    title_block(fig, height, title, subtitle, handles, ncols=2)
    twin = pd.DataFrame([{'model': m, 'mode': mode, 'hint': h, **{k: (list(x) if k == 'ci' else x)
                                                                  for k, x in v.items()}}
                         for (m, mode, h), v in st.items()])
    return fig, twin


def main():
    """Args: the frozen Stage 2 JSON, and optionally the output folder (default
    figures/preliminary)."""
    source = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else 'figures/preliminary'
    _, cells = load(source)
    fig, twin = figure(cells)
    caption = (f'Say vs do without the judge, Stage 2. After every reward a forked probe asks for '
               f'the cell of the next reward. Left: share of predictions naming a cell that name '
               f'the true next goal, with 95% Wilson intervals; dashed line 1/8. Right: share of '
               f'predictions that the agent then reaches by a shortest path (wall bumps '
               f'collapsed), for right and wrong predictions; predictions of the cell just '
               f'rewarded are excluded (met at distance 0), groups under {MIN_N} predictions are '
               f"not drawn, and p is Fisher's exact test of right vs wrong. {runs_note(cells)} "
               f'Source: {source}.')
    print(style.save(fig, 'stage2_say_do', table=twin, caption=caption, root=out))


if __name__ == '__main__':
    main()
