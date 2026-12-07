# -*- coding: utf-8 -*-
"""
Created on Thu Dec 3 2026

@author: aharris

Stage 2 rule reports (plan 2026-12-03), methods: how many themes. Two panels against k: the
silhouette (cosine) of the k-means fit, and its stability (mean ARI between the full fit and fits
to 80% subsamples, with the worst of 20 as a tick). The rule, fixed before any fit: the highest
silhouette among k with stability >= 0.8.

    python -m abcdbench.plotting.fig_themes_k results/hypotheses_2026-12-03.json
"""
# %%
import sys

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt                                     # noqa: E402
import pandas as pd                                                  # noqa: E402

from abcdbench.plotting import style                                 # noqa: E402
from abcdbench.plotting.prelim import block_height, title_block      # noqa: E402
from abcdbench.plotting.themes import load                           # noqa: E402


def figure(f):
    style.setup()
    curve, k = pd.DataFrame(f['k_curve']), f['k']
    chosen = curve[curve.k == k].iloc[0]
    robust = ', '.join(f'{key.replace("qwen3-embedding-", "Qwen3-Embedding-")} {v:.2f}'
                       for key, v in f['robustness_ari'].items())
    title = f'k = {k}: the best silhouette among stable clusterings'
    subtitle = (f'k-means on {len(f["reports"]):,} rule reports ({f["dims"]} PCA dimensions of '
                f'Qwen3-Embedding-4B). Left: silhouette (cosine). Right: stability, mean ARI of '
                f'fits to 20 subsamples of 80% against the full fit (tick: the worst); dotted: '
                f'the 0.8 bar. Chosen k {k}: silhouette {chosen.silhouette:.3f}, stability '
                f'{chosen.stability:.2f}. Agreement with other representations at k = {k} (ARI): '
                f'{robust}.')
    top = block_height(subtitle, legend=False) + 0.1
    height = top + 1.9 + 0.5
    fig, (a, b) = plt.subplots(1, 2, figsize=(style.FULL, height), gridspec_kw={'wspace': 0.25})
    fig.subplots_adjust(left=0.08, right=0.98, top=1 - top / height, bottom=0.5 / height)
    for ax, col, label in ((a, 'silhouette', 'Silhouette'), (b, 'stability', 'Stability (ARI)')):
        ax.plot(curve.k, curve[col], color=style.INK, marker='o', ms=4)
        ax.plot([k], [chosen[col]], ls='', marker='o', ms=8, color=style.FAMILY['qwen3'])
        ax.set_xlabel('k (themes)', fontsize=8)
        ax.set_ylabel(label, fontsize=8)
        ax.set_xticks(curve.k)
        ax.tick_params(length=0, labelsize=7)
    b.scatter(curve.k, curve.stability_min, marker='_', s=40, color=style.MUTED)
    b.axhline(f['stable'], color=style.MUTED, ls=(0, (1, 2)), lw=1)
    b.set_ylim(0, 1.02)
    title_block(fig, height, title, subtitle)
    return fig, curve


def main():
    source = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else 'figures/preliminary'
    f = load(source)
    fig, twin = figure(f)
    caption = (f'Choice of k for the rule-report themes. k-means (20 initialisations per fit) for '
               f'k = 4-16 on {f["dims"]}-dimension PCA of {f["embedder"]["hf"]} embeddings, '
               f'renormalised. Silhouette: cosine, all reports. Stability: mean adjusted Rand '
               f'index between the full fit and each of 20 fits to random 80% subsamples, '
               f'predicted on all reports. Rule (fixed before fitting): the highest silhouette '
               f'among k with stability >= {f["stable"]}. Source: {source}.')
    print(style.save(fig, 'hypotheses_themes_k', table=twin, caption=caption, root=out))


if __name__ == '__main__':
    main()
