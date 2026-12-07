# -*- coding: utf-8 -*-
"""
Created on Thu Dec 3 2026

@author: aharris

Stage 2 rule reports (plan 2026-12-03): the map of themes. Every in-scope session-end rule report
is a dot on a 2D t-SNE of its masked text's embedding (Qwen3-Embedding-4B; cell and step
references masked). Themes are k-means clusters in the embedding space (k by the freeze's rule),
marked by a numbered badge at each theme's median position and named in the list beside the
map. Dot colour is the model family (Qwen3 8B blue, gpt-oss-120b ink), as in every Stage 2
figure. Bottom row: each arm's reports in its colour over everyone's in grey.

t-SNE keeps neighbourhoods, not distances: near dots wrote similar rules; far ones only differ.

    python -m abcdbench.plotting.fig_themes_map results/hypotheses_2026-12-03.json
"""
# %%
import sys
import textwrap

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt                                     # noqa: E402
import numpy as np                                                   # noqa: E402
import pandas as pd                                                  # noqa: E402
from matplotlib import patheffects                                   # noqa: E402
from matplotlib.lines import Line2D                                  # noqa: E402

from abcdbench.plotting import style                                 # noqa: E402
from abcdbench.plotting.prelim import block_height, title_block      # noqa: E402
from abcdbench.plotting.themes import (ARM_COLOR, ARM_SHORT, load, theme_color,  # noqa: E402
                                       theme_name)

FAMILY_COLOR = {'qwen3-8b': style.FAMILY['qwen3'], 'gpt-oss-120b': style.INK}
HALO = [patheffects.withStroke(linewidth=2.2, foreground=style.SURFACE)]


def badge(ax, x, y, t, k, size=13):
    ax.scatter([x], [y], s=size ** 2, color=theme_color(t, k), edgecolor=style.SURFACE,
               linewidth=1.5, zorder=6)
    ax.text(x, y, str(t + 1), ha='center', va='center', fontsize=7 if t < 9 else 6,
            fontweight='bold', color=style.SURFACE if t in (0, 5, 6, 7) else style.INK, zorder=7)


def figure(f):
    style.setup()
    rows, k = f['reports'], f['k']
    xy = np.array([[r['x'], r['y']] for r in rows])
    theme = np.array([r['theme'] for r in rows])
    fam = np.array([r['model'] for r in rows])
    centres = [np.median(xy[theme == t], axis=0) for t in range(k)]
    oss_share = [np.mean(fam[theme == t] == 'gpt-oss-120b') for t in range(k)]
    one_family = sum(s >= 0.8 or s <= 0.2 for s in oss_share)
    title = (f'{len(rows):,} rule reports fall into {k} themes; {one_family} of them come almost '
             f'only from one model family')
    subtitle = (f"Every session-end rule report of Stage 2 ({len({(r['root'], r['cell'], r['run']) for r in rows})} "
                f'runs, sessions 1-20) placed by a 2D t-SNE of its text embedding '
                f"(Qwen3-Embedding-4B, cell and step references masked). Themes: k-means in the "
                f"embedding space, k = {k} by the highest silhouette among stable k (bootstrap "
                f"ARI >= 0.8); numbered at each theme's median position. Blue: Qwen3 8B, any mode; "
                f'ink: gpt-oss-120b, any effort. Bottom: each arm over all reports in grey. Near '
                f'dots stated similar rules; distances between far groups mean little.')
    handles = [Line2D([], [], ls='', marker='o', color=FAMILY_COLOR['qwen3-8b'], ms=5,
                      label='Qwen3 8B'),
               Line2D([], [], ls='', marker='o', color=style.INK, ms=5, label='gpt-oss-120b')]
    top = block_height(subtitle) + 0.1
    main_h, arm_h, gap, foot = 3.9, 1.0, 0.35, 0.15
    height = top + main_h + gap + arm_h + foot
    fig = plt.figure(figsize=(style.FULL, height))
    ax = fig.add_axes([0.01, (foot + arm_h + gap) / height, 0.58, main_h / height])
    order = np.random.default_rng(0).permutation(len(rows))
    ax.scatter(xy[order, 0], xy[order, 1], s=4, c=[FAMILY_COLOR[m] for m in fam[order]],
               alpha=0.45, linewidths=0, rasterized=True)
    for t, (x, y) in enumerate(centres):
        badge(ax, x, y, t, k)
    ax.set_axis_off()
    ax.set_aspect('equal', adjustable='datalim')
    # the list of themes beside the map
    lx = fig.add_axes([0.61, (foot + arm_h + gap) / height, 0.38, main_h / height])
    lx.set_axis_off()
    step = min(0.105, 0.98 / k)
    for t in range(k):
        y = 0.98 - t * step
        badge(lx, 0.035, y, t, k, size=11)
        th = f['themes'][t]
        name = '\n'.join(textwrap.wrap(theme_name(f, t), 34)[:2])
        lx.text(0.085, y + 0.004, name, va='center', ha='left', fontsize=7.5, color=style.INK,
                linespacing=1.1)
        lx.text(1.0, y + 0.004, f"{th['n']:,}\n{oss_share[t]:.0%} gpt-oss", va='center',
                ha='right', fontsize=6.5, color=style.INK_2, linespacing=1.1)
    lx.set_xlim(0, 1)
    lx.set_ylim(0.98 - k * step, 1.02)
    lx.text(1.0, 1.02 + 0.01, 'reports', ha='right', va='bottom', fontsize=6.5, color=style.MUTED)
    # one small map per arm
    arms = f['arms']
    w = 0.98 / len(arms)
    for i, a in enumerate(arms):
        bx = fig.add_axes([0.01 + i * w, foot / height, w * 0.94, arm_h / height])
        mine = np.array([r['arm'] == a for r in rows])
        bx.scatter(xy[~mine, 0], xy[~mine, 1], s=1, color='#ebeae4', linewidths=0,
                   rasterized=True)
        bx.scatter(xy[mine, 0], xy[mine, 1], s=1.6, color=ARM_COLOR[a], linewidths=0,
                   rasterized=True)
        bx.set_axis_off()
        bx.set_aspect('equal', adjustable='datalim')
        bx.set_title(f'{ARM_SHORT[a]}\n{mine.sum():,} reports', fontsize=6.5, color=style.INK_2,
                     fontweight='normal', loc='center', pad=2, linespacing=1.1)
    title_block(fig, height, title, subtitle, handles, ncols=2)
    twin = pd.DataFrame([{'theme': t + 1, 'name': theme_name(f, t), 'n': f['themes'][t]['n'],
                          'x_median': centres[t][0], 'y_median': centres[t][1],
                          'share_gpt_oss': oss_share[t], **f['themes'][t]['by_arm']}
                         for t in range(k)])
    return fig, twin


def main():
    """Args: the hypotheses freeze, and optionally the output folder (default
    figures/preliminary)."""
    source = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else 'figures/preliminary'
    f = load(source)
    fig, twin = figure(f)
    print(twin.to_string(index=False))
    caption = (f"The themes of Stage 2's session-end rule reports. Each dot is one report "
               f"({len(f['reports']):,}; the cells and runs the Stage 2 freeze reads), placed by "
               f"t-SNE (perplexity 30, cosine, seed 0) of its embedding by "
               f"{f['embedder']['hf']} (revision {f['embedder']['revision'][:8]}), with the "
               f"instruction '{f['instruction']}' and cell and step references masked. Themes: "
               f"k-means (k = {f['k']}, 50 initialisations) on the embeddings reduced to "
               f"{f['dims']} PCA dimensions; k is the highest silhouette among k = 4-16 whose "
               f"bootstrap stability (mean ARI, 20 subsamples of 80%) is at least {f['stable']}. "
               f"Theme names are Claude's reading of the reports nearest each centre (a draft for "
               f"Adam). Robustness (ARI at the same k): "
               + ', '.join(f'{key} {v:.2f}' for key, v in f['robustness_ari'].items())
               + f'. Source: {source}.')
    print(style.save(fig, 'hypotheses_themes_map', table=twin, caption=caption, root=out))


if __name__ == '__main__':
    main()
