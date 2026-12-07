# -*- coding: utf-8 -*-
"""
Created on Wed Nov 4 2026

@author: aharris

Stage 1 against model size, every form (LOG 2026-11-04): small multiples with one row per form
(written route, step by step, told loop, step by step at depth) and one column per mode, in the
chosen ABCD format. x = parameters on a log axis; one line per family in its hue, with 95% Wilson
whiskers; gpt-oss-120b, low and high effort, as ink diamonds in the thinking column. The depth row
draws the default prompts hollow on a dashed line and the current cell restated filled on a solid
line. The 0.9 gate is dashed on the step-by-step and depth rows. Extends fig_spatial_scaling,
which draws the step-by-step row alone.

    python -m abcdbench.plotting.fig_size_forms results/stage1_v2.json
        results/stage1_restate_v2.json [out folder]
"""
# %%
import sys

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt                                     # noqa: E402
import pandas as pd                                                  # noqa: E402
from matplotlib.lines import Line2D                                  # noqa: E402

from abcdbench.analysis.choose_format import choose                  # noqa: E402
from abcdbench.analysis.stage1 import load_table                     # noqa: E402
from abcdbench.config import load                                   # noqa: E402
from abcdbench.plotting import style                                 # noqa: E402
from abcdbench.plotting.fig_spatial import FORMAT_NAME              # noqa: E402
from abcdbench.plotting.fig_spatial_scaling import EFFORTS, PANELS, TICKS  # noqa: E402
from abcdbench.plotting.prelim import block_height, title_block      # noqa: E402

FORMS = {'open': 'Written route', 'closed': 'Step by step', 'told': 'Told loop',
         'deep': 'At depth'}
FAMILIES = ('qwen3', 'gemma3', 'llama3')
PANEL, FOOT, LEFT = 1.45, 0.55, 0.85             # inches


def series(df, models, form, mode, family):
    rows = df[(df.form == form) & (df['mode'] == mode) &
              df.model.map(lambda m: models[m]['family'] == family)]
    return rows.assign(x=rows.model.map(lambda m: models[m]['params_b'])).sort_values('x')


def draw(ax, rows, hue, marker, filled=True, ls='-'):
    if not len(rows):
        return
    ax.errorbar(rows.x, rows.rate, yerr=[rows.rate - rows.lo, rows.hi - rows.rate], fmt='none',
                ecolor=hue, elinewidth=1, capsize=0, alpha=0.6 if filled else 0.35, zorder=2)
    ax.plot(rows.x, rows.rate, color=hue, ls=ls, alpha=1 if filled else 0.55, zorder=3)
    ax.plot(rows.x, rows.rate, ls='', marker=marker, mfc=hue if filled else style.SURFACE,
            mec=hue, mew=1.5, zorder=4)


def figure(default, restated, models, gate=0.9):
    style.setup()
    chosen, _, _ = choose(default, models, gate)
    d, r = (t[t.format == chosen] for t in (default, restated))
    title = 'Every family navigates better with size, but told loops and long histories lag behind'
    subtitle = (f'Shortest-path rate in {FORMAT_NAME[chosen]} against parameters, per form and mode, '
                f'with 95% Wilson intervals. Written route and step by step: 72 ordered start-goal '
                f'pairs, twice (n = 144). Told loop: four visible goals in order, leg rate over 20 '
                f'loops of 2 laps. At depth: step by step after a scripted ABCD run of 32-35k tokens '
                f'(n = 72), default prompts hollow on a dashed line, the current cell restated '
                f'filled. Grey dashed line: the {gate} gate.')
    handles = [Line2D([], [], color=style.FAMILY[f], label=style.FAMILY_LABEL[f]) for f in FAMILIES]
    handles += [Line2D([], [], ls='', marker='D', color=style.REFERENCE,
                       label='gpt-oss-120b, low and high'),
                Line2D([], [], ls=(0, (2, 1.5)), marker='o', mfc=style.SURFACE, mec=style.INK_2,
                       mew=1.5, color=style.INK_2, label='At depth, default'),
                Line2D([], [], ls='-', marker='o', mfc=style.INK_2, mec=style.INK_2,
                       color=style.INK_2, label='At depth, restated')]
    matplotlib.rcParams['legend.handlelength'] = 3
    top = block_height(subtitle) + 0.35
    height = top + PANEL * len(FORMS) + FOOT
    fig, axes = plt.subplots(len(FORMS), len(PANELS), figsize=(style.FULL, height), sharex=True,
                             sharey=True, gridspec_kw={'hspace': 0.28, 'wspace': 0.08})
    fig.subplots_adjust(left=LEFT / style.FULL, right=0.98, top=1 - top / height,
                        bottom=FOOT / height)
    for i, form in enumerate(FORMS):
        for j, mode in enumerate(PANELS):
            ax = axes[i, j]
            for family in FAMILIES:
                hue = style.FAMILY[family]
                if form == 'deep':
                    draw(ax, series(d, models, form, mode, family), hue, style.MARKER[mode],
                         filled=False, ls=(0, (3, 2)))
                    draw(ax, series(r, models, form, mode, family), hue, style.MARKER[mode])
                else:
                    draw(ax, series(d, models, form, mode, family), hue, style.MARKER[mode])
            if mode == 'thinking':
                for effort, dx in EFFORTS.items():
                    x = models['gpt-oss-120b']['params_b'] * dx
                    for table, filled in ((d, form != 'deep'), (r, True)) if form == 'deep' \
                            else ((d, True),):
                        ref = table[(table.model == 'gpt-oss-120b') & (table['mode'] == effort) &
                                    (table.form == form)]
                        if len(ref):
                            ax.plot([x], ref.rate, ls='', marker='D', mec=style.REFERENCE,
                                    mfc=style.REFERENCE if filled else style.SURFACE, mew=1.5,
                                    zorder=5)
            if form in ('closed', 'deep'):
                ax.axhline(gate, color=style.MUTED, lw=0.75, ls=(0, (4, 3)), zorder=1)
            ax.set_xscale('log')
            ax.set_xlim(0.45, 260)
            ax.set_xticks(TICKS, [f'{t}B' for t in TICKS])
            ax.minorticks_off()
            ax.set_ylim(-0.03, 1.05)
            ax.set_yticks([0, 0.5, 1], ['0', '0.5', '1'])
            ax.tick_params(length=0)
            if i == 0:
                ax.set_title(PANELS[mode], fontsize=9, loc='left', fontweight='bold')
            if j == 0:
                ax.set_ylabel(FORMS[form], fontsize=8.5)
    fig.supxlabel('Parameters, log scale', x=(LEFT / style.FULL + 0.98) / 2, y=0.08 / height,
                  fontsize=8, color=style.INK_2)
    title_block(fig, height, title, subtitle, handles, ncols=3)
    keys = ['model', 'mode', 'form']
    twin = d[keys + ['rate', 'lo', 'hi', 'n']].merge(
        r[r.form == 'deep'][keys + ['rate']].rename(columns={'rate': 'rate_restated'}),
        on=keys, how='left')
    twin['params_b'] = twin.model.map(lambda m: models[m]['params_b'])
    return fig, chosen, twin.sort_values(['form', 'mode', 'params_b'])


def main():
    """Args: the default and the restated Stage 1 tables, and optionally the output folder
    (default figures/)."""
    default, restated = sys.argv[1:3]
    out = sys.argv[3] if len(sys.argv) > 3 else 'figures'
    cfg = load()
    gate, models = cfg['spatial']['gate'], cfg['models']
    fig, chosen, twin = figure(load_table(default), load_table(restated), models, gate)
    caption = (f'Stage 1 shortest-path rates in {FORMAT_NAME[chosen]} against parameters, one row per '
               f'form and one column per mode, 95% Wilson whiskers. Written route and step by step: '
               f'72 ordered start-goal pairs twice (n = 144); told loop: four visible goals in order, '
               f'leg shortest-path rate over 20 loops of 2 laps; at depth: step by step after a '
               f'scripted 32-35k-token ABCD run (n = 72), default prompts (hollow, dashed) and with '
               f'the current cell restated (filled, solid). gpt-oss-120b: ink diamonds, low and high '
               f'effort. Dashed horizontal line: the {gate} gate. Tables: {default} and {restated}.')
    print(style.save(fig, 'size_forms', table=pd.DataFrame(twin), caption=caption, root=out))


if __name__ == '__main__':
    main()
