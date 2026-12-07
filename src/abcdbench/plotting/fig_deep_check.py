# -*- coding: utf-8 -*-
"""
Created on Thu Oct 29 2026

@author: aharris

Stage 1, navigation at depth: the step-by-step shortest-path rate in the chosen ABCD format with a
short context (hollow marker) and after a full scripted ABCD run (filled marker), per model-mode,
as dumbbells in the family hue; gpt-oss-120b in ink. Rows grouped by family as in figure 2; a last
column gives both rates. The 0.9 gate is a dashed reference line; the title counts the
model-modes that pass it with a short context and still pass at depth.

    python -m abcdbench.plotting.fig_deep_check results/stage1_v2.json [out folder]
"""
# %%
import sys
import textwrap

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt                                     # noqa: E402
from matplotlib.lines import Line2D                                  # noqa: E402

from abcdbench.analysis.choose_format import choose                  # noqa: E402
from abcdbench.analysis.stage1 import load_table                     # noqa: E402
from abcdbench.config import load                                   # noqa: E402
from abcdbench.plotting import style                                 # noqa: E402
from abcdbench.plotting.fig_spatial import FORMAT_NAME, MODE_LABEL, label_rows, row_order  # noqa: E402
from abcdbench.spatial import PAIRS                                  # noqa: E402

ROW, FOOT, LEFT = 0.2, 0.45, 1.2                 # inches: row height, bottom and left margins
LINE = 0.135                                     # inches per subtitle line at 7.5 pt


def gaps(deep, models, chosen):
    """'model, modes' for every model-mode in the chosen format with no complete deep cell yet."""
    out = {}
    for m in models:
        todo = [MODE_LABEL[k] for k in models[m]['modes'] if (m, k) not in deep.index]
        if chosen in models[m].get('formats', [chosen]) and todo:
            out[models[m]['hf'].split('/')[-1]] = todo
    return [f"{name}, {', '.join(todo)}" for name, todo in out.items()]


def figure(df, models, gate=0.9):
    """Cells still being written (fewer than one walk per ordered pair) are left out and named in
    the subtitle. Returns the figure, the chosen format, the deep rows shown and the gaps."""
    style.setup()
    chosen, _, _ = choose(df, models, gate)
    short, deep = (df[(df.form == form) & (df.format == chosen)].set_index(['model', 'mode'])
                   for form in ('closed', 'deep'))
    deep = deep[deep.n >= len(PAIRS)]
    rows = row_order(deep.reset_index(), models)
    missing = gaps(deep, models, chosen)
    passing = [k for k in deep.index if short.rate.get(k, 0) >= gate]
    title = (f'After a full-run history, {sum(deep.rate[k] >= gate for k in passing)} of '
             f'{len(passing)} gate-passing model-modes still pass')
    subtitle = textwrap.wrap(
        f'Step-by-step shortest-path rate in {FORMAT_NAME[chosen]}: with a short context, and '
        f'after a full scripted ABCD run of {deep.depth.min() / 1000:.0f}-'
        f'{deep.depth.max() / 1000:.0f}k tokens, the depth real runs reach.'
        + (f" Not yet run: {'; '.join(missing)}." if missing else ''), 125)
    top = 0.27 + LINE * len(subtitle) + 0.45      # then the legend, then the column titles
    height = top + ROW * len(rows) + FOOT
    fig, (ax, col) = plt.subplots(1, 2, figsize=(style.FULL, height), sharey=True,
                                  gridspec_kw={'width_ratios': [1, 0.2], 'wspace': 0.03})
    fig.subplots_adjust(left=LEFT / style.FULL, right=0.99, top=1 - top / height,
                        bottom=FOOT / height)
    for i, (m, mode) in enumerate(rows):
        if mode is None:
            continue
        hue = style.FAMILY.get(models[m]['family'], style.REFERENCE)
        d, marker = deep.rate[m, mode], style.MARKER[mode]
        s = short.rate.get((m, mode))
        if s is not None:
            ax.plot([s, d], [i, i], color=hue, alpha=0.45, solid_capstyle='butt', zorder=2)
            ax.plot([s], [i], ls='', marker=marker, mfc=style.SURFACE, mec=hue, mew=1.5,
                    zorder=3)
        ax.plot([d], [i], ls='', marker=marker, mfc=hue, mec=hue, mew=1.5, zorder=4)
        col.text(0.05, i, f'{s:.3f} → {d:.3f}' if s is not None else f'{d:.3f}', va='center',
                 fontsize=7, color=style.INK_2)
    ax.axvline(gate, color=style.MUTED, lw=0.75, ls=(0, (4, 3)), zorder=1)
    ax.text(gate, -0.5, f'{gate} gate ', ha='right', va='bottom', fontsize=7, color=style.MUTED)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.grid(axis='x')
    ax.grid(axis='y', visible=False)
    ax.set_xlabel('Shortest-path rate, step by step')
    ax.spines['left'].set_visible(False)
    label_rows(ax, rows, models)
    col.set_title('Short → deep', fontsize=8, loc='left', color=style.INK_2, pad=4)
    col.set_xlim(0, 1)
    col.axis('off')
    for a in (ax, col):
        a.tick_params(length=0)
    fig.suptitle(title, x=0.01, y=1 - 0.04 / height, ha='left', va='top', fontsize=10,
                 fontweight='bold')
    fig.text(0.01, 1 - 0.27 / height, '\n'.join(subtitle), ha='left', va='top', fontsize=7.5,
             color=style.INK_2)
    handles = [Line2D([], [], ls='', marker='o', mfc=style.SURFACE, mec=style.INK_2, mew=1.5,
                      label=f"Short context, n = {int(short.n.max())}"),
               Line2D([], [], ls='', marker='o', mfc=style.INK_2, mec=style.INK_2, mew=1.5,
                      label=f"After a scripted ABCD run, n = {len(PAIRS)}")]
    fig.legend(handles=handles, ncols=2, loc='upper left', frameon=False, fontsize=7.5,
               bbox_to_anchor=(0.01, 1 - (0.35 + LINE * len(subtitle)) / height),
               borderaxespad=0, handletextpad=0.3, columnspacing=1.6)
    return fig, chosen, deep, missing


def main():
    """Args: the Stage 1 table, and optionally the output folder (default figures/)."""
    source = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else 'figures'
    cfg = load()
    gate, models = cfg['spatial']['gate'], cfg['models']
    fig, chosen, deep, missing = figure(load_table(source), models, gate)
    lo, hi = deep.depth.min() / 1000, deep.depth.max() / 1000
    caption = (f'Step-by-step shortest-path rate in {FORMAT_NAME[chosen]} per model-mode: hollow, '
               f'a short context (72 ordered start-goal pairs, twice); filled, the same walks once '
               f'each after a full scripted ABCD run of {lo:.0f}-{hi:.0f}k tokens (H1, 20 '
               f'sessions x 75 steps, a rule-knowing agent). Dashed line: the {gate} gate.'
               + (f" Not yet run: {'; '.join(missing)}." if missing else ''))
    print(style.save(fig, 'deep_check', table=deep.reset_index(), caption=caption, root=out))


if __name__ == '__main__':
    main()
