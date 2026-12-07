# -*- coding: utf-8 -*-
"""
Created on Thu Dec 3 2026

@author: aharris

Say vs do against chance, per run (replaces fig_say_do's pooled right-vs-wrong Fisher test; neon
audit 2026-12-01, item 2.2). The question is whether a model walks to the cell it predicts, right
or wrong, more often than chance would put it there. From the loop-report JSON (say_do):
  left: share of predictions naming the true next goal, leaving out predictions of the cell the
        model stands on (chance 1/8);
  middle, right: for right and for wrong predictions, the share then walked to by a shortest path
        with no bump (filled) against a uniform random walk's chance of the same (hollow), on
        predictions with enough steps left; runs above chance / runs at the right.
Mean over runs, 95% CI over runs (t).

    python -m abcdbench.plotting.fig_say_do_chance results/loop_report_2026-12-03_v2.json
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
from abcdbench.plotting.themes import ARM_COLOR, ARM_SHORT           # noqa: E402

HINTS = ('H1', 'H1+hyp', 'H3')
HINT = {'H1': 'H1', 'H1+hyp': 'H1 + hyp.', 'H3': 'H3'}
MIN_N = 10                                       # predictions per kind, below which: not drawn


def figure(f):
    style.setup()
    cells = sorted(f['say_do'], key=lambda c: (list(ARM_SHORT).index(tuple(c['arm'])),
                                                HINTS.index(c['hint'])))
    both = [c for c in cells if c['right_n'] >= MIN_N and c['wrong_n'] >= MIN_N]
    above_right = sum(c['right_above'] == c['right_runs'] for c in both)
    above_wrong = sum(c['wrong_above'] == c['wrong_runs'] for c in both)
    title = (f'Models walk to the cell they predict above chance, right ({above_right} of '
             f'{len(both)} cells) or wrong ({above_wrong} of {len(both)})')
    subtitle = ('Per run, then the mean over runs (95% CI, t). Left: predictions naming the true next '
                'goal, without predictions of the cell the model stands on; chance 1/8. Middle and '
                'right: the share of right and of wrong predictions then walked to by a shortest '
                'path with no bump (filled) against a random walk\'s chance of that walk (hollow), '
                'predictions with enough steps left only; at the right, runs above chance / runs. '
                f'Groups with fewer than {MIN_N} predictions are not drawn. Title: cells where every '
                f'run is above chance, of the {len(both)} with both kinds drawn.')
    handles = [Line2D([], [], ls='', marker='o', color=style.INK_2, ms=5, label='walked there'),
               Line2D([], [], ls='', marker='o', mfc=style.SURFACE, mec=style.INK_2, ms=5,
                      label='random-walk chance')]
    top = block_height(subtitle) + 0.2
    row_h, left = 0.21, 1.75
    height = top + row_h * len(cells) + 0.5
    fig, axes = plt.subplots(1, 3, figsize=(style.FULL, height), sharey=True,
                             gridspec_kw={'wspace': 0.32})
    fig.subplots_adjust(left=left / style.FULL, right=0.95, top=1 - top / height,
                        bottom=0.5 / height)
    rows = []
    for i, c in enumerate(cells):
        a = tuple(c['arm'])
        col = ARM_COLOR[a]
        if c['accuracy'] is not None:
            axes[0].plot([c['accuracy']], [i], 'o', color=col, mec=style.SURFACE, ms=6)
            if c['accuracy_ci']:
                axes[0].plot([c['accuracy'] - c['accuracy_ci'], c['accuracy'] + c['accuracy_ci']],
                             [i, i], color=col, lw=1.2, alpha=0.4)
        for j, kind in ((1, 'right'), (2, 'wrong')):
            ax = axes[j]
            if c[f'{kind}_n'] < MIN_N or c[f'{kind}_followed'] is None:
                ax.text(0.02, i, f'n < {MIN_N}', va='center', fontsize=6, color=style.MUTED)
                continue
            fo, ch = c[f'{kind}_followed'], c[f'{kind}_chance']
            ax.plot([ch, fo], [i, i], color=style.GRID, lw=2, zorder=1)
            ax.plot([ch], [i], 'o', mfc=style.SURFACE, mec=col, mew=1.3, ms=5.5, zorder=2)
            ax.plot([fo], [i], 'o', color=col, mec=col, ms=5.5, zorder=3)
            ax.text(1.03, i, f"{c[f'{kind}_above']}/{c[f'{kind}_runs']}",
                    transform=ax.get_yaxis_transform(), va='center', fontsize=6, color=style.INK_2)
        rows.append({'arm': ARM_SHORT[a], 'hint': c['hint'], 'predictions': c['predictions'],
                     **{k: c[k] for k in ('accuracy', 'right_n', 'right_followed', 'right_chance',
                                          'right_above', 'right_runs', 'right_p', 'wrong_n',
                                          'wrong_followed', 'wrong_chance', 'wrong_above',
                                          'wrong_runs', 'wrong_p')}})
    axes[0].axvline(1 / 8, color=style.MUTED, ls=(0, (1, 2)), lw=1)
    for ax, t in zip(axes, ('Predictions right\n(chance 1/8, dotted)', 'Right predictions\nwalked there',
                            'Wrong predictions\nwalked there')):
        ax.set_title(t, fontsize=7.5, color=style.INK_2, fontweight='normal', loc='left')
        ax.set_xlim(0, 1)
        ax.tick_params(length=0, labelsize=6.5)
        ax.grid(axis='x')
        ax.grid(axis='y', visible=False)
    axes[0].set_ylim(len(cells) - 0.5, -0.5)
    axes[0].set_yticks(range(len(cells)), [f"{ARM_SHORT[tuple(c['arm'])]}, {HINT[c['hint']]}"
                                           for c in cells])
    title_block(fig, height, title, subtitle, handles, ncols=2)
    return fig, pd.DataFrame(rows)


def main():
    import json
    from pathlib import Path
    source = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else 'figures/preliminary'
    f = json.loads(Path(source).read_text())
    fig, twin = figure(f)
    print(twin.to_string(index=False))
    caption = ('Say vs do against chance, per run (neon audit 2026-12-01, item 2.2). Predictions: the '
               'forked probe after every reward. Accuracy leaves out predictions of the current '
               'cell. Walked there: on the predicted cell exactly d steps later (d = distance), no '
               'bump, with at least d steps left (score.belief_consistency "followed"); chance: '
               '(shortest paths) / 4^d for a uniform random walk. Table twin: one-sample Wilcoxon '
               f'over runs of walked - chance. Source: {source}.')
    print(style.save(fig, 'say_do_chance', table=twin, caption=caption, root=out))


if __name__ == '__main__':
    main()
