# -*- coding: utf-8 -*-
"""
Created on Thu Dec 3 2026

@author: aharris

Stage 2 rule reports (plan 2026-12-03): each theme's share across a run, untold. One panel per
theme; x the 5-session blocks; one line per arm (Qwen3 8B in blue steps by mode, gpt-oss in ink
greys), over the untold cells (H1 and H1 + past hypotheses; each run's block share, mean over
runs of both cells). 95% CIs over runs are in the table twin, not drawn (seven washes would
hide the lines).

    python -m abcdbench.plotting.fig_themes_time results/hypotheses_2026-12-03.json
"""
# %%
import sys
import textwrap

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt                                     # noqa: E402
import numpy as np                                                   # noqa: E402
import pandas as pd                                                  # noqa: E402
from matplotlib.lines import Line2D                                  # noqa: E402

from abcdbench.plotting import style                                 # noqa: E402
from abcdbench.plotting.prelim import block_height, title_block      # noqa: E402
from abcdbench.plotting.themes import ARM_COLOR, ARM_SHORT, load, theme_color, theme_name  # noqa: E402
from abcdbench.analysis.measures import ci95_half                   # noqa: E402

BLOCKS = [(1, 5), (6, 10), (11, 15), (16, 20)]
COLS = 4


def block_shares(f, a, t, hints=('H1', 'H1+hyp')):
    """Per block: mean, 95% CI half-width and runs of the run's share in theme t."""
    runs = {}
    for r in f['reports']:
        if r['arm'] == a and r['hint'] in hints:
            runs.setdefault((r['root'], r['cell'], r['run']), []).append(r)
    out = []
    for lo, hi in BLOCKS:
        v = [np.mean([r['theme'] == t for r in g if lo <= r['session'] <= hi])
             for g in runs.values() if any(lo <= r['session'] <= hi for r in g)]
        v = np.array(v)
        out.append((v.mean() if len(v) else np.nan,
                    ci95_half(v), len(v)))
    return out


def figure(f):
    style.setup()
    k, arms = f['k'], f['arms']
    data = {(a, t): block_shares(f, a, t) for a in arms for t in range(k)}
    change = {(a, t): data[a, t][-1][0] - data[a, t][0][0] for a in arms for t in range(k)}
    (a_up, t_up) = max(change, key=lambda key: np.nan_to_num(change[key]))
    title = (f'Untold, the largest shift is {ARM_SHORT[a_up]} moving into theme {t_up + 1} '
             f'({data[a_up, t_up][0][0]:.0%} to {data[a_up, t_up][-1][0]:.0%})')
    subtitle = ('Share of each arm\'s rule reports in each theme by 5-session block, for the '
                'untold cells (H1 and H1 + its past reports; per run, then the mean over runs). '
                'Qwen3 8B in blue, darker for more thought (action-only, CoT, thinking 16k, '
                'thinking no cap); gpt-oss-120b in greys (low, high 8k, high no cap). 95% CIs '
                'over runs are in the table twin.')
    handles = [Line2D([], [], color=ARM_COLOR[a], label=ARM_SHORT[a]) for a in arms]
    n_rows = int(np.ceil(k / COLS))
    top = block_height(subtitle) + 0.35
    panel_h = 1.15
    height = top + n_rows * panel_h + 0.4
    fig, axes = plt.subplots(n_rows, COLS, figsize=(style.FULL, height), sharex=True,
                             sharey=True, squeeze=False,
                             gridspec_kw={'hspace': 0.55, 'wspace': 0.1})
    fig.subplots_adjust(left=0.06, right=0.99, top=1 - top / height, bottom=0.4 / height)
    x = np.arange(1, 5)
    ymax = max(0.2, max(np.nan_to_num(p[0]) for v in data.values() for p in v) * 1.08)
    rows = []
    for t in range(n_rows * COLS):
        ax = axes.flat[t]
        if t >= k:
            ax.set_axis_off()
            continue
        for a in arms:
            v = data[a, t]
            ax.plot(x, [p[0] for p in v], color=ARM_COLOR[a], lw=1.3, marker='o', ms=2.5,
                    mec=ARM_COLOR[a])
            rows += [{'theme': t + 1, 'name': theme_name(f, t), 'arm': ARM_SHORT[a],
                      'block': f'{lo}-{hi}', 'share': p[0], 'ci_half': p[1], 'runs': p[2]}
                     for (lo, hi), p in zip(BLOCKS, v)]
        ax.set_title(f'{t + 1}. ' + textwrap.shorten(theme_name(f, t), 30, placeholder='…'),
                     fontsize=7, color=style.INK, fontweight='normal', loc='left', pad=3)
        ax.add_patch(plt.Rectangle((-0.09, 1.03), 0.05, 0.09, transform=ax.transAxes,
                                   color=theme_color(t, k), clip_on=False))
        ax.set_ylim(0, ymax)
        ax.set_xticks(x, ['1', '6', '11', '16'])
        ax.tick_params(length=0, labelsize=6.5)
    fig.supxlabel('First session of each 5-session block', fontsize=7.5, color=style.INK_2,
                  y=0.06 / height)
    title_block(fig, height, title, subtitle, handles, ncols=4)
    return fig, pd.DataFrame(rows)


def main():
    source = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else 'figures/preliminary'
    f = load(source)
    fig, twin = figure(f)
    caption = ('Theme shares of the untold Stage 2 rule reports (H1 and H1 + past hypotheses) by '
               '5-session block and arm: per run, the share of the block\'s reports in the theme; '
               'mean over runs (table twin: 95% CI half-widths, runs). Themes as in the themes '
               f'map. Source: {source}.')
    print(style.save(fig, 'hypotheses_themes_time', table=twin, caption=caption, root=out))


if __name__ == '__main__':
    main()
