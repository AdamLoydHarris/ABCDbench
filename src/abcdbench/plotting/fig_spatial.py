# -*- coding: utf-8 -*-
"""
Created on Mon Oct 26 2026

@author: aharris

Figure 2, the spatial test: shortest-path rate per model-mode (rows, grouped by family, small to
large) and location format (columns), one panel per form. Sequential blue with a labelled scale;
the chosen format (analysis.choose_format) is labelled in bold, and a last column gives the gate:
its step-by-step rate with a pass or fail status icon, explained in the legend.

    python -m abcdbench.plotting.fig_spatial results/stage1_v2.json [out folder, default figures]
"""
# %%
import sys
import textwrap

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt                                     # noqa: E402
from matplotlib.colors import LinearSegmentedColormap                # noqa: E402
from matplotlib.lines import Line2D                                  # noqa: E402

from abcdbench.analysis.choose_format import choose                  # noqa: E402
from abcdbench.analysis.stage1 import load_table                     # noqa: E402
from abcdbench.config import load                                   # noqa: E402
from abcdbench.formats import FORMATS                                # noqa: E402
from abcdbench.plotting import style                                 # noqa: E402

FORMAT_LABEL = {'grid': 'ASCII\ngrid', 'rowcol': 'Row &\ncolumn', 'numbered': 'Cell\nnumber',
                'natural': 'Named\ncell'}
FORMAT_NAME = {'grid': 'ASCII grid', 'rowcol': 'row and column', 'numbered': 'cell number',
               'natural': 'named cell'}
FORMAT_TITLE = {'grid': 'ASCII-grid', 'rowcol': 'Row-and-column', 'numbered': 'Cell-number',
                'natural': 'Named-cell'}
FORMS = {'open': 'Written route', 'closed': 'Step by step', 'told': 'Told loop'}
MODE_LABEL = {'action': 'action-only', 'cot': 'CoT', 'thinking': 'thinking',
              'low': 'low effort', 'high': 'high effort'}
BLUE = LinearSegmentedColormap.from_list('blue', [style.BLUE[k] for k in sorted(style.BLUE)])
ROW, TOP, FOOT, LEFT = 0.18, 1.15, 0.7, 1.2       # inches: row height; margins above, below, left
PASS = dict(marker=r'$\checkmark$', s=30, linewidths=0, color=style.STATUS['good'])
FAIL = dict(marker='x', s=16, linewidths=1.3, color=style.STATUS['critical'])


def row_order(df, models):
    """Rows grouped by family, small to large; a header row (None) opens each family."""
    order = []
    for family in ('qwen3', 'gemma3', 'llama3', 'gpt-oss'):
        members = sorted((m for m in df['model'].unique() if models[m]['family'] == family),
                         key=lambda m: models[m]['params_b'])
        block = [(m, mode) for m in members for mode in models[m]['modes']
                 if ((df['model'] == m) & (df['mode'] == mode)).any()]
        if block:
            order += [(family, None)] + block
    return order


def row_label(models, m, mode):
    if mode is None:
        return style.FAMILY_LABEL[m]
    size = '' if models[m]['family'] == 'gpt-oss' else f"{models[m]['params_b']:g}B · "
    return size + MODE_LABEL[mode]


def label_rows(ax, rows, models):
    """Row labels on a y axis spanning the rows (-0.5 to n - 0.5), bold family headers, and a
    family rail beside each block of rows, 0.056 in left of the axis whatever its width."""
    ax.set_yticks(range(len(rows)), [row_label(models, m, mode) for m, mode in rows])
    ax.tick_params(axis='y', pad=7)
    for label, (m, mode) in zip(ax.get_yticklabels(), rows):
        if mode is None:
            label.set_fontweight('bold')
            label.set_color(style.INK)
    width = ax.get_position().width * ax.figure.get_figwidth()
    i = 0
    while i < len(rows):
        family, j = rows[i][0], i + 1
        while j < len(rows) and rows[j][1] is not None:
            j += 1
        ax.add_patch(plt.Rectangle((-0.056 / width, 1 - j / len(rows)), 0.019 / width,
                                   (j - i - 1) / len(rows), transform=ax.transAxes,
                                   color=style.FAMILY.get(family, style.REFERENCE), clip_on=False))
        i = j


def figure(df, models, gate=0.9):
    style.setup()
    rows = row_order(df, models)
    chosen, _, gates = choose(df, models, gate)
    forms = [f for f in FORMS if (df['form'] == f).any()]
    height = TOP + ROW * len(rows) + FOOT
    fig, axes = plt.subplots(1, len(forms) + 1, figsize=(style.FULL, height), sharey=True,
                             gridspec_kw={'wspace': 0.06,
                                          'width_ratios': [1] * len(forms) + [0.4]})
    fig.subplots_adjust(left=LEFT / style.FULL, right=0.995, top=1 - TOP / height,
                        bottom=FOOT / height)
    cmap = BLUE.copy()
    cmap.set_bad(style.SURFACE)
    for ax, form in zip(axes, forms):
        grid = np.full((len(rows), len(FORMATS)), np.nan)
        for i, (m, mode) in enumerate(rows):
            for j, fmt in enumerate(FORMATS):
                cell = df[(df.model == m) & (df['mode'] == mode) & (df.format == fmt) &
                          (df.form == form)] if mode else []
                if len(cell):
                    grid[i, j] = cell.rate.iloc[0]
        image = ax.imshow(np.ma.masked_invalid(grid), cmap=cmap, vmin=0, vmax=1, aspect='auto')
        ax.xaxis.tick_top()                        # before styling: the top labels are other objects
        ax.set_xticks(range(len(FORMATS)), [FORMAT_LABEL[f] for f in FORMATS], fontsize=7)
        for label, fmt in zip(ax.get_xticklabels(), FORMATS):
            if fmt == chosen:
                label.set_fontweight('bold')
                label.set_color(style.INK)
        ax.set_title(FORMS[form], fontsize=9, loc='left', fontweight='bold', pad=6)
    ax = axes[-1]                                  # the gate: chosen format, step by step
    closed = df[(df.form == 'closed') & (df.format == chosen)].set_index(['model', 'mode']).rate
    for i, (m, mode) in enumerate(rows):
        if mode is None:
            continue
        if (m, mode) not in gates.index:
            ax.text(0.5, i, 'not run', ha='center', va='center', fontsize=7, color=style.MUTED)
            continue
        ax.scatter([0], [i], zorder=3, **(PASS if gates[m, mode] else FAIL))
        ax.text(0.3, i, f'{closed[m, mode]:.3f}', va='center', fontsize=7, color=style.INK_2)
    ax.set_xlim(-0.4, 1.6)
    ax.set_xticks([0.6], [f'Step by step\n≥ {gate}'], fontsize=7)
    ax.set_title('Gate', fontsize=9, loc='left', fontweight='bold', pad=6)
    for ax in axes:
        ax.xaxis.tick_top()
        ax.grid(False)
        ax.tick_params(length=0)
        for side in ax.spines:
            ax.spines[side].set_visible(False)
    label_rows(axes[0], rows, models)
    first, second = axes[0].get_position(), axes[1].get_position()
    bar = fig.colorbar(image, orientation='horizontal',
                       cax=fig.add_axes([first.x0, (FOOT - 0.3) / height, first.width,
                                         0.07 / height]))
    bar.set_label('Shortest-path rate', color=style.INK_2, fontsize=7.5)
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0, labelsize=7)
    icons = [Line2D([], [], ls='', marker=PASS['marker'], markersize=7, markeredgewidth=0,
                    color=PASS['color'], label='passes'),
             Line2D([], [], ls='', marker='x', markersize=4.5, markeredgewidth=1.3,
                    color=FAIL['color'], markeredgecolor=FAIL['color'], label='below the gate')]
    fig.legend(handles=icons, ncols=2, loc='upper left',
               bbox_to_anchor=(second.x0, (FOOT - 0.14) / height), borderaxespad=0,
               title=f'Gate: step by step in {FORMAT_NAME[chosen]}, ≥ {gate}', title_fontsize=7.5,
               alignment='left', frameon=False, fontsize=7.5, handletextpad=0.3,
               columnspacing=1.2)
    return fig


def main():
    """Args: the Stage 1 table (or an output folder), and optionally the output folder for the
    figure (default figures/; a preview can go elsewhere)."""
    source = sys.argv[1] if len(sys.argv) > 1 else 'data/spatial'
    out = sys.argv[2] if len(sys.argv) > 2 else 'figures'
    cfg = load()
    gate = cfg['spatial']['gate']
    df = load_table(source)
    chosen, means, gates = choose(df, cfg['models'], gate)
    fig = figure(df, cfg['models'], gate)
    height = fig.get_figheight()
    fig.suptitle(f'{FORMAT_TITLE[chosen]} locations work best; {gates.sum()} of {len(gates)} '
                 f'model-modes pass the {gate} gate', x=0.01, y=1 - 0.05 / height, ha='left',
                 va='top', fontsize=10, fontweight='bold')
    n = df.groupby('form')['n'].max().to_dict()
    voters = df[(df.form == 'closed') & ~df.model.map(lambda m: 'formats' in cfg['models'][m])]
    ranking = ', '.join(f'{FORMAT_NAME[f]} {v:.3f}' for f, v in
                        means.sort_values(ascending=False).items())
    subtitle = (f"Shortest-path rate, n = {n.get('closed', 0)} per cell for routes and step by "
                f"step. The ABCD format has the best mean step-by-step rate over the "
                f"{len(voters.groupby(['model', 'mode']))} model-modes that ran all four: "
                f"{ranking}.")
    fig.text(0.01, 1 - 0.3 / height, textwrap.fill(subtitle, 130), ha='left', va='top',
             fontsize=7.5, color=style.INK_2)
    caption = (f"Shortest-path rate per model-mode and location format. Written route and step by "
               f"step: the 72 ordered start-goal pairs, twice each (n = {n.get('open', 0)} and "
               f"{n.get('closed', 0)} per cell); told loop: legs over {n.get('told', 0)} loops of "
               f"2 laps. The ABCD format is the one with the best mean step-by-step rate over the "
               f"model-modes that ran every format ({ranking}); Gemma 3 1B ran cell numbers only "
               f"and does not vote. Gate: step by step in that format, >= {gate}, per model-mode.")
    print(style.save(fig, 'spatial_test', table=df, caption=caption, root=out))


if __name__ == '__main__':
    main()
