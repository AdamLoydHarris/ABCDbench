# -*- coding: utf-8 -*-
"""
Created on Fri Oct 30 2026

@author: aharris

Stage 1, the RESTATE fix (LOG 2026-10-29, 2026-10-30): the step-by-step shortest-path rate in the
chosen ABCD format with the default prompts (hollow marker) and with the current cell restated
above every question (filled marker), per model-mode, as dumbbells in the family hue; gpt-oss-120b
in ink. One panel with a short context, one after a full scripted ABCD run; rows grouped by family
as in figure 2; a last column gives both rates at depth. The 0.9 gate is a dashed reference line;
the title counts the gate-passing model-modes that still pass at depth either way.

    python -m abcdbench.plotting.fig_restate results/stage1_v2.json results/stage1_restate_v1.json
        [out folder]
"""
# %%
import sys
import textwrap

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt                                     # noqa: E402
import pandas as pd                                                  # noqa: E402
from matplotlib.lines import Line2D                                  # noqa: E402

from abcdbench.analysis.choose_format import choose                  # noqa: E402
from abcdbench.analysis.stage1 import load_table                     # noqa: E402
from abcdbench.config import load                                   # noqa: E402
from abcdbench.plotting import style                                 # noqa: E402
from abcdbench.plotting.fig_deep_check import gaps                   # noqa: E402
from abcdbench.plotting.fig_spatial import FORMAT_NAME, label_rows, row_order  # noqa: E402
from abcdbench.spatial import PAIRS                                  # noqa: E402

ROW, FOOT, LEFT = 0.2, 0.45, 1.2                 # inches: row height, bottom and left margins
LINE = 0.135                                     # inches per subtitle line at 7.5 pt
FORMS = {'closed': 'Short context', 'deep': 'After a scripted ABCD run'}


def rates(df, chosen):
    """{form: rate per (model, mode)} in the chosen format; deep cells still being written (fewer
    than one walk per ordered pair) are left out."""
    out = {}
    for form in FORMS:
        cells = df[(df.form == form) & (df.format == chosen)].set_index(['model', 'mode'])
        out[form] = cells[cells.n >= len(PAIRS)] if form == 'deep' else cells
    return out


def passing(r, gate):
    """Model-modes that pass the gate with a short context, and those of them that pass at depth."""
    short = [k for k in r['deep'].index if r['closed'].rate.get(k, 0) >= gate]
    return short, [k for k in short if r['deep'].rate[k] >= gate]


def figure(default, restated, models, gate=0.9):
    """`default`, `restated`: Stage 1 tables. Rows are the model-modes with a complete restated
    deep cell. Returns the figure, the chosen format, the table twin and the gaps."""
    style.setup()
    chosen, _, _ = choose(default, models, gate)
    r0, r1 = rates(default, chosen), rates(restated, chosen)
    rows = row_order(r1['deep'].reset_index(), models)
    missing = gaps(r1['deep'], models, chosen)
    (short0, deep0), (short1, deep1) = passing(r0, gate), passing(r1, gate)
    same = set(short0) == set(short1)
    title = (f'With the current cell restated, {len(deep1)} of {len(short1)} gate-passing '
             f'model-modes still pass at depth, up from {len(deep0)}'
             + ('' if same else f' of {len(short0)}'))
    depth = r1['deep'].depth
    subtitle = textwrap.wrap(
        f'Step-by-step shortest-path rate in {FORMAT_NAME[chosen]}, with the default prompts and '
        f'with the current cell restated above every question ("You are now at row 2, column '
        f'3."). Left, a short context; right, after a full scripted ABCD run of '
        f'{depth.min() / 1000:.0f}-{depth.max() / 1000:.0f}k tokens, the depth real runs reach. '
        f'Where the two coincide, only the filled marker shows. '
        + (f'The same {len(short1)} model-modes pass the {gate} gate with a short context either '
           f'way.' if same else f'{len(short0)} pass the {gate} gate with a short context by '
           f'default, {len(short1)} restated.')
        + (f" Not yet run: {'; '.join(missing)}." if missing else ''), 125)
    top = 0.27 + LINE * len(subtitle) + 0.75      # then the legend, then the panel titles
    height = top + ROW * len(rows) + FOOT
    fig, axes = plt.subplots(1, 3, figsize=(style.FULL, height), sharey=True,
                             gridspec_kw={'width_ratios': [1, 1, 0.5], 'wspace': 0.06})
    fig.subplots_adjust(left=LEFT / style.FULL, right=0.99, top=1 - top / height,
                        bottom=FOOT / height)
    *panels, col = axes
    for ax, form in zip(panels, FORMS):
        for i, (m, mode) in enumerate(rows):
            if mode is None:
                continue
            hue = style.FAMILY.get(models[m]['family'], style.REFERENCE)
            marker, a, b = style.MARKER[mode], r0[form].rate.get((m, mode)), r1[form].rate[m, mode]
            if a is not None:
                ax.plot([a, b], [i, i], color=hue, alpha=0.45, solid_capstyle='butt', zorder=2)
                ax.plot([a], [i], ls='', marker=marker, mfc=style.SURFACE, mec=hue, mew=1.5,
                        zorder=3)
            ax.plot([b], [i], ls='', marker=marker, mfc=hue, mec=hue, mew=1.5, zorder=4)
        ax.axvline(gate, color=style.MUTED, lw=0.75, ls=(0, (4, 3)), zorder=1)
        ax.text(gate, -0.5, f'{gate} gate ', ha='right', va='bottom', fontsize=7,
                color=style.MUTED)
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(len(rows) - 0.5, -0.5)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ['0', '0.25', '0.5', '0.75', '1'])
        ax.grid(axis='x')
        ax.grid(axis='y', visible=False)
        ax.spines['left'].set_visible(False)
        n = int(r1[form].n.max())
        ax.set_title(f'{FORMS[form]}, n = {n}', fontsize=8, loc='left', color=style.INK_2,
                     fontweight='bold', pad=14)
    fig.supxlabel('Shortest-path rate, step by step', x=(LEFT / style.FULL + 0.99 - 0.17) / 2,
                  y=0.04 / height, fontsize=9, color=style.INK_2)
    label_rows(panels[0], rows, models)
    for i, (m, mode) in enumerate(rows):
        if mode is not None:
            a, b = r0['deep'].rate.get((m, mode)), r1['deep'].rate[m, mode]
            col.text(0.05, i, f'{a:.3f} → {b:.3f}' if a is not None else f'{b:.3f}',
                     va='center', fontsize=7, color=style.INK_2)
    col.set_title('At depth,\ndefault → restated', fontsize=8, loc='left', color=style.INK_2,
                  fontweight='bold', pad=14)
    col.set_xlim(0, 1)
    col.axis('off')
    for a in axes:
        a.tick_params(length=0)
    fig.suptitle(title, x=0.01, y=1 - 0.04 / height, ha='left', va='top', fontsize=10,
                 fontweight='bold')
    fig.text(0.01, 1 - 0.27 / height, '\n'.join(subtitle), ha='left', va='top', fontsize=7.5,
             color=style.INK_2)
    handles = [Line2D([], [], ls='', marker='o', mfc=style.SURFACE, mec=style.INK_2, mew=1.5,
                      label='Default prompts'),
               Line2D([], [], ls='', marker='o', mfc=style.INK_2, mec=style.INK_2, mew=1.5,
                      label='Current cell restated')]
    fig.legend(handles=handles, ncols=2, loc='upper left', frameon=False, fontsize=7.5,
               bbox_to_anchor=(0.01, 1 - (0.35 + LINE * len(subtitle)) / height),
               borderaxespad=0, handletextpad=0.3, columnspacing=1.6)
    keys = [k for k in rows if k[1] is not None]
    twin = pd.DataFrame([{'model': m, 'mode': mode,
                          **{f'{form}_{tag}': r[form].rate.get((m, mode))
                             for form in FORMS for tag, r in (('default', r0), ('restated', r1))},
                          'n_closed': int(r1['closed'].n[m, mode]),
                          'n_deep': int(r1['deep'].n[m, mode]),
                          'depth_restated': int(r1['deep'].depth[m, mode])} for m, mode in keys])
    return fig, chosen, twin, missing


def main():
    """Args: the default and the restated Stage 1 tables, and optionally the output folder
    (default figures/)."""
    default, restated = sys.argv[1:3]
    out = sys.argv[3] if len(sys.argv) > 3 else 'figures'
    cfg = load()
    gate, models = cfg['spatial']['gate'], cfg['models']
    fig, chosen, twin, missing = figure(load_table(default), load_table(restated), models, gate)
    lo, hi = twin.depth_restated.min() / 1000, twin.depth_restated.max() / 1000
    caption = (f'Step-by-step shortest-path rate in {FORMAT_NAME[chosen]} per model-mode, with the '
               f'default prompts (hollow) and with the current cell restated above every question, '
               f'"You are now at ..." (filled). Left: a short context (72 ordered start-goal '
               f'pairs, twice); right: the same walks once each after a full scripted ABCD run of '
               f'{lo:.0f}-{hi:.0f}k tokens (H1, 20 sessions x 75 steps, a rule-knowing agent). '
               f'The two prompts walk the same start-goal pairs with the same seeds; paired '
               f"McNemar tests in docs/LOG.md, 2026-10-30. Dashed line: the {gate} gate. Tables: "
               f'{default} and {restated}.'
               + (f" Not yet run: {'; '.join(missing)}." if missing else ''))
    print(style.save(fig, 'restate', table=twin, caption=caption, root=out))


if __name__ == '__main__':
    main()
