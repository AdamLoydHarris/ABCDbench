# -*- coding: utf-8 -*-
"""
Created on Thu Dec 3 2026

@author: aharris

Stage 2 rule reports (plan 2026-12-03): how the themes move across a run. Alluvial panels, rows
H1, H1 + past hypotheses and H3, columns the seven arms. Each panel's four columns are the
5-session blocks; a stratum is the share of the block's reports in a theme (stacked in theme
order, so neighbours are adjacent palette slots); a ribbon joins a report to the same run's
report five sessions later (s -> s + 5), coloured by where it starts. Heights are shares of the
panel's pairs, so arms with different run counts compare.

    python -m abcdbench.plotting.fig_themes_flow results/hypotheses_2026-12-03.json
"""
# %%
import sys

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt                                     # noqa: E402
import numpy as np                                                   # noqa: E402
import pandas as pd                                                  # noqa: E402
from matplotlib.patches import PathPatch, Rectangle                  # noqa: E402
from matplotlib.path import Path as MPath                            # noqa: E402

from abcdbench.plotting import style                                 # noqa: E402
from abcdbench.plotting.prelim import block_height, title_block      # noqa: E402
from abcdbench.plotting.themes import (ARM_SHORT, HINT_SHORT, OTHER, THEME, load,  # noqa: E402
                                       theme_name)

HINTS = ('H1', 'H1+hyp', 'H3')
BAR, GAPF = 0.16, 0.006           # stratum width (x units); vertical gap between strata (share)
PANEL_H, LEFT = 1.05, 0.62


def colour(t):
    return THEME[t] if t < len(THEME) else OTHER


def ribbon(ax, x0, y0a, y0b, x1, y1a, y1b, color):
    """A band from [y0a, y0b] at x0 to [y1a, y1b] at x1 with S-shaped edges."""
    xm = (x0 + x1) / 2
    verts = [(x0, y0a), (xm, y0a), (xm, y1a), (x1, y1a), (x1, y1b), (xm, y1b), (xm, y0b),
             (x0, y0b), (x0, y0a)]
    codes = [MPath.MOVETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4, MPath.LINETO,
             MPath.CURVE4, MPath.CURVE4, MPath.CURVE4, MPath.CLOSEPOLY]
    ax.add_patch(PathPatch(MPath(verts, codes), facecolor=color, edgecolor='none', alpha=0.38,
                           zorder=1))


def panel(ax, flows, k):
    """Draw one alluvial; returns the per-block shares (k x 4)."""
    n = np.zeros((3, k, k))
    for fl in flows:
        n[fl['from_block'], fl['from'], fl['to']] += fl['n']
    total = n.sum((1, 2))
    if not total.sum():
        ax.set_axis_off()
        return None
    stack = np.zeros((4, k))
    for b in range(3):
        stack[b] += n[b].sum(1) / max(total[b], 1)
    stack[3] = n[2].sum(0) / max(total[2], 1)
    usable = 1 - GAPF * (k - 1)
    tops = {}
    for b in range(4):
        y = 1.0
        for t in range(k):
            h = stack[b, t] * usable
            tops[b, t] = (y - h, y)
            if h > 0:
                ax.add_patch(Rectangle((b - BAR / 2, y - h), BAR, h, facecolor=colour(t),
                                       edgecolor=style.SURFACE, linewidth=0.8, zorder=3))
            y -= h + (GAPF if h > 0 else 0)
    for b in range(3):
        out_used = {t: tops[b, t][1] for t in range(k)}
        in_used = {t: tops[b + 1, t][1] for t in range(k)}
        for s in range(k):
            for t in range(k):
                if not n[b, s, t]:
                    continue
                h0 = h1 = n[b, s, t] / total[b] * usable   # the same pairs at both ends
                ribbon(ax, b + BAR / 2, out_used[s], out_used[s] - h0, b + 1 - BAR / 2,
                       in_used[t], in_used[t] - h1, colour(s))
                out_used[s] -= h0
                in_used[t] -= h1
    ax.set_xlim(-0.2, 3.2)
    ax.set_ylim(-0.02, 1.02)
    ax.set_axis_off()
    return stack


def figure(f):
    style.setup()
    k, arms = f['k'], f['arms']
    pers = {(tuple(x['arm']), x['hint']): x['mean'] for x in f['persistence']}
    h1 = [pers[a, 'H1'] for a in arms]
    hyp = [pers[a, 'H1+hyp'] for a in arms]
    title = (f'With its past reports in view, every arm keeps one idea '
             f'({min(hyp):.2f}-{max(hyp):.2f} vs {min(h1):.2f}-{max(h1):.2f})')
    subtitle = ('Each panel: the themes of one arm\'s rule reports across the four 5-session '
                'blocks of a run (left to right: sessions 1-5, 6-10, 11-15, 16-20). Strata: '
                'share of reports in each theme; ribbons: a report joined to the same run\'s '
                'report five sessions later, coloured by its theme. Heights are shares, so arms '
                'with 4, 5 or 10 runs compare. Rows: told only that a rule exists (H1), the same '
                'with its own past reports in context (H1 + hyp.), told the rule (H3). Title: '
                'share of consecutive sessions whose reports share a theme, mean over runs, range '
                'over the 7 arms.')
    top = block_height(subtitle, legend=False) + 0.1
    legend_h = 0.18 * int(np.ceil(min(k, 9) / 3)) + 0.15
    height = top + PANEL_H * len(HINTS) + 0.25 + legend_h
    fig = plt.figure(figsize=(style.FULL, height))
    w = (0.99 - LEFT / style.FULL) / len(arms)
    rows = []
    for i, h in enumerate(HINTS):
        for j, a in enumerate(arms):
            ax = fig.add_axes([LEFT / style.FULL + j * w, 1 - (top + 0.25 + (i + 1) * PANEL_H)
                               / height, w * 0.94, PANEL_H * 0.86 / height])
            fl = [x for x in f['flows'] if x['arm'] == a and x['hint'] == h]
            stack = panel(ax, fl, k)
            if stack is not None:
                for b in range(4):
                    for t in range(k):
                        rows.append({'arm': ARM_SHORT[a], 'hint': h, 'block': b + 1,
                                     'theme': t + 1, 'share': stack[b, t]})
            if i == 0:
                ax.set_title(ARM_SHORT[a].replace(', ', ',\n').replace(' think', '\nthink'),
                             fontsize=6.8, color=style.INK_2, fontweight='normal', loc='center',
                             pad=3, linespacing=1.1)
            if j == 0:
                ax.text(-0.35, 0.5, HINT_SHORT[h], transform=ax.transData, ha='right',
                        va='center', fontsize=7.5, color=style.INK)
    names = [(t, theme_name(f, t)) for t in range(min(k, len(THEME)))]
    if k > len(THEME):
        names.append((len(THEME), f'{len(THEME) + 1}-{k}. ' + '; '.join(
            theme_name(f, t, 18) for t in range(len(THEME), k))))
    ncols = 3
    for idx, (t, name) in enumerate(names):
        r, c = divmod(idx, ncols)
        x = 0.01 + c * 0.33
        y = (legend_h - 0.12 - r * 0.18) / height
        fig.patches.append(Rectangle((x, y - 0.035 / height), 0.012, 0.09 / height,
                                     transform=fig.transFigure, facecolor=colour(t),
                                     edgecolor='none'))
        fig.text(x + 0.018, y + 0.01 / height, f'{t + 1}. {name}' if t < len(THEME) else name,
                 fontsize=6.3, color=style.INK_2, va='center')
    title_block(fig, height, title, subtitle)
    return fig, pd.DataFrame(rows)


def main():
    """Args: the hypotheses freeze, and optionally the output folder (default
    figures/preliminary)."""
    source = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else 'figures/preliminary'
    f = load(source)
    fig, twin = figure(f)
    caption = ('Theme flows of the Stage 2 rule reports by 5-session block, per arm and hint. '
               'Strata: share of the block\'s reports (those with a report five sessions later '
               'in the same run; the last block: those five sessions after block 3) in each '
               'theme. Ribbons: pairs (session s, session s + 5) of the same run, coloured by the '
               'theme at s. Themes as in the themes map (k-means on Qwen3-Embedding-4B '
               f'embeddings, k = {f["k"]}). Source: {source}.')
    print(style.save(fig, 'hypotheses_themes_flow', table=twin, caption=caption, root=out))


if __name__ == '__main__':
    main()
