# -*- coding: utf-8 -*-
"""
Created on Thu Dec 3 2026

@author: aharris

The behavioural zero-shot test, three ways (neon audit 2026-12-01, items 2.1 and 2.3; added
2026-12-03). On the first trial of a session with >= 3 laps: does the agent go from D straight to A
(DA) more often than it returns to A early (CA, BA: 'return') or heads for another known goal (DB,
DC: 'known')? Versions: faithful (mouse paper), matched (pre-registered headline: only sessions
whose control legs cannot be cut short by their own goal), and matched at equal distance (matched,
then DA compared with controls of the same distance; the matching leaves no distance-4 control,
which biased matched against DA). Rows: cells with at least 10 eligible sessions in the half;
DA filled, controls hollow; Wilcoxon over runs at the right.

    python -m abcdbench.plotting.fig_zero_shot results/loop_report_2026-12-03_v2.json
"""
# %%
import sys

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt                                     # noqa: E402
import pandas as pd                                                  # noqa: E402
from matplotlib.lines import Line2D                                  # noqa: E402

from abcdbench.plotting import style                                 # noqa: E402
from abcdbench.plotting.prelim import block_height, title_block      # noqa: E402
from abcdbench.plotting.themes import ARM_COLOR, ARM_SHORT           # noqa: E402

VERSIONS = [('faithful', 'Faithful'), ('matched', 'Matched (headline)'),
            ('matched_distance', 'Matched, equal distance')]
COMPS = [('return', 'vs early return to A (C, B to A)'), ('known', 'vs another known goal (D to B, C)')]
HINT = {'H1': 'H1', 'H1+hyp': 'H1 + hyp.', 'H3': 'H3'}
MIN_SESSIONS = 10


def figure(f, half='late'):
    style.setup()
    cells = [c for c in f['zero_shot'] if c['eligible'] >= MIN_SESSIONS]
    cells.sort(key=lambda c: (list(ARM_SHORT).index(tuple(c['arm'])), c['hint']))
    get = {(c['arm_label'], c['hint']): {(t['version'], t['comparison']): t for t in c['tests']
                                         if t['half'] == half} for c in cells}
    n_pass = sum(all((get[c['arm_label'], c['hint']][('matched', comp)]['diff'] or 0) > 0 and
                     (get[c['arm_label'], c['hint']][('matched', comp)]['p'] or 1) < 0.05
                     for comp, _ in COMPS) for c in cells)
    title = (f'Behavioural zero-shot, sessions {"11-20" if half == "late" else "1-10"}: '
             f'{n_pass} of {len(cells)} cells pass the matched test')
    subtitle = ('First trial of sessions with at least 3 laps. Filled: D to A by a shortest path; '
                'hollow: the controls. Faithful: scored as in the mouse paper; matched '
                '(pre-registered): only sessions whose control legs cannot be cut short by '
                'their own goal; equal distance: '
                'matched, then D to A against controls of the same distance (matching leaves no '
                'distance-4 control, a bias against D to A). Mean over runs; Wilcoxon over runs '
                f'at the right (two-sided; run counts below 3 runs). Cells with at least '
                f'{MIN_SESSIONS} eligible sessions.')
    handles = [Line2D([], [], ls='', marker='o', color=style.INK_2, ms=5, label='D to A'),
               Line2D([], [], ls='', marker='o', mfc=style.SURFACE, mec=style.INK_2, ms=5,
                      label='controls')]
    top = block_height(subtitle) + 0.25
    row_h, left = 0.28, 1.45
    panel_h = row_h * len(cells) + 0.45
    height = top + 2 * panel_h + 0.35
    fig, axes = plt.subplots(2, 3, figsize=(style.FULL, height), sharey=True, sharex=True,
                             gridspec_kw={'hspace': 0.35, 'wspace': 0.32})
    fig.subplots_adjust(left=left / style.FULL, right=0.92, top=1 - top / height,
                        bottom=0.35 / height)
    rows = []
    for r, (comp, comp_label) in enumerate(COMPS):
        for j, (version, v_label) in enumerate(VERSIONS):
            ax = axes[r, j]
            for i, c in enumerate(cells):
                t = get[c['arm_label'], c['hint']][(version, comp)]
                if t['n_runs'] in (0, None) or t['DA'] is None:
                    continue
                col = ARM_COLOR[tuple(c['arm'])]
                ax.plot([t['control'], t['DA']], [i, i], color=style.GRID, lw=2, zorder=1)
                ax.plot([t['control']], [i], 'o', mfc=style.SURFACE, mec=col, mew=1.3, ms=5.5)
                ax.plot([t['DA']], [i], 'o', color=col, mec=col, ms=5.5, zorder=3)
                p, nr = t['p'], int(t['n_runs'])
                lab = (f'{nr} run' + ('s' if nr > 1 else '') if nr < 3 else
                       '' if p is None else f'p {p:.3f}' if p >= 0.001 else 'p<.001')
                ax.text(1.03, i, lab,
                        transform=ax.get_yaxis_transform(), va='center', fontsize=5.6,
                        color=style.INK_2)
                rows.append({'arm': c['arm_label'], 'hint': c['hint'], 'half': half,
                             'version': version, 'comparison': comp, **t})
            if r == 0:
                ax.set_title(v_label, fontsize=7.5, color=style.INK_2, fontweight='normal',
                             loc='left')
            ax.set_xlim(0, 1.02)
            ax.tick_params(length=0, labelsize=6.5)
            ax.grid(axis='x')
            ax.grid(axis='y', visible=False)
        axes[r, 0].set_ylabel(comp_label, fontsize=6.5, color=style.INK_2)
    axes[0, 0].set_ylim(len(cells) - 0.5, -0.5)
    axes[0, 0].set_yticks(range(len(cells)), [f"{ARM_SHORT[tuple(c['arm'])]}, {HINT[c['hint']]} "
                                              f"({c['eligible']})" for c in cells])
    title_block(fig, height, title, subtitle, handles, ncols=2)
    return fig, pd.DataFrame(rows)


def main():
    import json
    from pathlib import Path
    source = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else 'figures/preliminary'
    f = json.loads(Path(source).read_text())
    for half in ('late', 'early'):
        fig, twin = figure(f, half)
        caption = (f'Behavioural zero-shot test on the first trial, sessions '
                   f'{"11-20" if half == "late" else "1-10"}, three versions (score.py: faithful, '
                   'matched, matched_distance). In brackets: eligible sessions (>= 3 laps) over the '
                   'whole run. Per-run means, Wilcoxon over runs (two-sided; the verdict needs DA '
                   f'above both control sets). Source: {source}.')
        print(style.save(fig, f'zero_shot_{half}', table=twin, caption=caption, root=out))


if __name__ == '__main__':
    main()
