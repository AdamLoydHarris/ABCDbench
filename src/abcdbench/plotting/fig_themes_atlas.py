# -*- coding: utf-8 -*-
"""
Created on Thu Dec 3 2026

@author: aharris

Stage 2 rule reports (plan 2026-12-03): an atlas of the themes. One small map per theme: its
reports in the theme's hue over all reports in grey (the t-SNE of fig_themes_map), titled with
its number, name and size, and under it the report nearest the theme's centre (the most typical
one, picked by rule), clipped.

    python -m abcdbench.plotting.fig_themes_atlas results/hypotheses_2026-12-03.json
"""
# %%
import sys
import textwrap

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt                                     # noqa: E402
import numpy as np                                                   # noqa: E402
import pandas as pd                                                  # noqa: E402

from abcdbench.plotting import style                                 # noqa: E402
from abcdbench.plotting.prelim import block_height, title_block      # noqa: E402
from abcdbench.plotting.themes import ARM_SHORT, load, theme_color, theme_name  # noqa: E402

COLS, MAP, TEXT, GAP = 4, 1.2, 1.0, 0.3          # inches
QUOTE = 140                                       # characters of the typical report


def clip(text, n=QUOTE):
    text = ' '.join(text.replace('**', '').split())
    return text if len(text) <= n else text[:n].rsplit(' ', 1)[0] + ' …'


def figure(f):
    style.setup()
    rows, k = f['reports'], f['k']
    xy = np.array([[r['x'], r['y']] for r in rows])
    theme = np.array([r['theme'] for r in rows])
    n_rows = int(np.ceil(k / COLS))
    title = (f'The {k} themes, each with its most typical report')
    subtitle = ('Each panel: one theme\'s reports in its colour over all reports in grey, on the '
                'map of the themes figure. Below: the report nearest the theme\'s centre in the '
                'embedding space (cell and step references as written), clipped at '
                f'{QUOTE} characters, with its arm, hint and session. Names are Claude\'s reading '
                'of the 10 nearest reports, a draft for Adam to rename, merge or split.')
    top = block_height(subtitle, legend=False) + 0.05
    cell_h = MAP + TEXT + GAP
    height = top + n_rows * cell_h + 0.1
    fig = plt.figure(figsize=(style.FULL, height))
    w = 0.98 / COLS
    twin = []
    for t in range(k):
        i, j = divmod(t, COLS)
        y0 = 1 - (top + i * cell_h + 0.28 + MAP) / height
        ax = fig.add_axes([0.01 + j * w, y0, w * 0.9, MAP / height])
        mine = theme == t
        ax.scatter(xy[~mine, 0], xy[~mine, 1], s=1, color='#ebeae4', linewidths=0,
                   rasterized=True)
        ax.scatter(xy[mine, 0], xy[mine, 1], s=2.2, linewidths=0, rasterized=True,
                   color=theme_color(t, k) if t < 8 else style.INK_2)
        ax.set_axis_off()
        ax.set_aspect('equal', adjustable='datalim')
        th = f['themes'][t]
        name = textwrap.wrap(theme_name(f, t), 26)
        ax.set_title(f"{t + 1}. " + '\n'.join(name[:2]), fontsize=7.5, color=style.INK,
                     loc='left', pad=3, fontweight='bold', linespacing=1.1)
        r = rows[th['nearest'][0]]
        quote = '\n'.join(textwrap.wrap('“' + clip(r['report']) + '”', 33)[:6])
        fig.text(0.01 + j * w, y0 - 0.04 / height, f"{th['n']:,} reports. Most typical:\n"
                 f"{ARM_SHORT[r['arm']]}, {r['hint']}, session {r['session']}", ha='left',
                 va='top', fontsize=6, color=style.MUTED, linespacing=1.2)
        fig.text(0.01 + j * w, y0 - 0.3 / height, quote, ha='left', va='top', fontsize=6.2,
                 color=style.INK_2, style='italic', linespacing=1.15)
        twin.append({'theme': t + 1, 'name': theme_name(f, t), 'n': th['n'],
                     'typical_report': r['report'], 'arm': ARM_SHORT[r['arm']],
                     'hint': r['hint'], 'run': r['run'], 'session': r['session']})
    title_block(fig, height, title, subtitle)
    return fig, pd.DataFrame(twin)


def main():
    """Args: the hypotheses freeze, and optionally the output folder (default
    figures/preliminary)."""
    source = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else 'figures/preliminary'
    f = load(source)
    fig, twin = figure(f)
    caption = (f"The {f['k']} themes of Stage 2's session-end rule reports, one panel each: the "
               f"theme's reports over all {len(f['reports']):,} (t-SNE map of the themes "
               f"figure), and the report nearest its k-means centre (cosine, in the "
               f"{f['dims']}-dimension PCA space of {f['embedder']['hf']} embeddings). Theme "
               f"names: Claude's reading of the 10 reports nearest each centre. Source: {source}.")
    print(style.save(fig, 'hypotheses_themes_atlas', table=twin, caption=caption, root=out))


if __name__ == '__main__':
    main()
