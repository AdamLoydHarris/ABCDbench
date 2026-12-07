# -*- coding: utf-8 -*-
"""
Created on Thu Oct 29 2026

@author: aharris

Stage 1, navigation against model size: the step-by-step shortest-path rate in the chosen ABCD
format (analysis.choose_format) per model and mode, with 95% Wilson intervals. x = parameters on a
log axis; one line per family in its hue, labelled at its end; one panel per mode. gpt-oss-120b,
low and high effort, is an ink reference marker in the thinking panel. The 0.9 gate is a dashed
reference line.

    python -m abcdbench.plotting.fig_spatial_scaling results/stage1_v2.json [out folder]
"""
# %%
import sys
import textwrap

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt                                     # noqa: E402
from matplotlib.lines import Line2D                                  # noqa: E402

from abcdbench.analysis.choose_format import choose                  # noqa: E402
from abcdbench.analysis.stage1 import load_table                     # noqa: E402
from abcdbench.config import load                                   # noqa: E402
from abcdbench.plotting import style                                 # noqa: E402
from abcdbench.plotting.fig_spatial import FORMAT_NAME              # noqa: E402

PANELS = {'action': 'Action-only', 'cot': 'CoT', 'thinking': 'Thinking'}
HEIGHT = 3.3                    # inches; title, subtitle, legend and panels placed in inches below
EFFORTS = {'low': 1 / 1.15, 'high': 1.15}         # gpt-oss: x offsets so the two markers both show
TICKS = [1, 3, 10, 30, 100]


def end_labels(ax, ends, gap=0.08, top=0.95):
    """Family names at each line's last point: above it if the line ends at the ceiling, else to
    its right, nudged apart where they would collide. Two ceiling labels within a factor of 4 in
    size are set to either side of their points (Gemma 3 27B and Llama 3.3 70B, 2026-11-04). A
    surface backing hides the gate line."""
    text = dict(fontsize=7.5, color=style.INK_2,
                bbox=dict(boxstyle='square,pad=0.1', fc=style.SURFACE, ec='none'))
    ceiling = sorted((e for e in ends if e[2] > top), key=lambda e: e[1])
    for i, (name, x, y) in enumerate(ceiling):
        near = [o[1] for j, o in enumerate(ceiling) if j != i and max(x, o[1]) / min(x, o[1]) < 4]
        ha, dx = ('center', 0) if not near else ('right', 3) if x < near[0] else ('left', -3)
        ax.annotate(name, (x, y), (dx, 7), textcoords='offset points', ha=ha, va='bottom',
                    **text)
    placed = []
    for name, x, y in sorted(ends, key=lambda e: e[2]):
        if y > top:
            continue
        placed.append((name, x, y, max(y, placed[-1][3] + gap) if placed else y))
    for name, x, y, ty in placed:
        ax.annotate(name, (x, y), (x * 1.3, ty), va='center', **text,
                    arrowprops=dict(arrowstyle='-', color=style.BASELINE, lw=0.75,
                                    shrinkA=0, shrinkB=4) if abs(ty - y) > 0.02 else None)


def figure(df, models, gate=0.9):
    style.setup()
    chosen, _, _ = choose(df, models, gate)
    closed = df[(df.form == 'closed') & (df.format == chosen)]
    fig, axes = plt.subplots(1, len(PANELS), figsize=(style.FULL, HEIGHT), sharey=True,
                             gridspec_kw={'wspace': 0.08})
    fig.subplots_adjust(left=0.08, right=0.97, top=1 - 1.05 / HEIGHT, bottom=0.5 / HEIGHT)
    for ax, (mode, title) in zip(axes, PANELS.items()):
        ends = []
        for family in ('qwen3', 'gemma3', 'llama3'):
            rows = closed[(closed['mode'] == mode) &
                          closed.model.map(lambda m: models[m]['family'] == family)]
            if not len(rows):
                continue
            rows = rows.assign(x=rows.model.map(lambda m: models[m]['params_b'])).sort_values('x')
            hue = style.FAMILY[family]
            ax.errorbar(rows.x, rows.rate, yerr=[rows.rate - rows.lo, rows.hi - rows.rate],
                        fmt='none', ecolor=hue, elinewidth=1, capsize=0, alpha=0.8, zorder=2)
            ax.plot(rows.x, rows.rate, color=hue, marker=style.MARKER[mode], zorder=3)
            ends.append((style.FAMILY_LABEL[family], rows.x.iloc[-1], rows.rate.iloc[-1]))
        if mode == 'thinking':
            for effort, dx in EFFORTS.items():
                ref = closed[(closed.model == 'gpt-oss-120b') & (closed['mode'] == effort)]
                if len(ref):
                    x = models['gpt-oss-120b']['params_b'] * dx
                    ax.plot([x], ref.rate, ls='', marker=style.MARKER[effort],
                            color=style.REFERENCE, zorder=4)
            ax.annotate('gpt-oss-120b,\nlow and high effort', (models['gpt-oss-120b']['params_b'],
                        0.96), (0, -14), textcoords='offset points', ha='center', va='top',
                        fontsize=7, color=style.INK_2)
        end_labels(ax, ends)
        ax.axhline(gate, color=style.MUTED, lw=0.75, ls=(0, (4, 3)), zorder=1)
        ax.set_xscale('log')
        ax.set_xlim(0.45, 260)
        ax.set_xticks(TICKS, [f'{t}B' for t in TICKS])
        ax.minorticks_off()
        ax.set_ylim(-0.02, 1.13)                   # room above 1 for the labels of lines ending there
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
        ax.set_title(title, fontsize=9, loc='left', fontweight='bold')
        ax.tick_params(length=0)
    axes[0].text(0.5, gate + 0.015, f'{gate} gate', fontsize=7, color=style.MUTED, va='bottom')
    axes[0].set_ylabel('Shortest-path rate, step by step')
    fig.supxlabel('Parameters, log scale', fontsize=8, color=style.INK_2, y=0.02)
    handles = [Line2D([], [], color=style.FAMILY[f], label=style.FAMILY_LABEL[f])
               for f in ('qwen3', 'gemma3', 'llama3')]
    handles.append(Line2D([], [], ls='', marker='D', color=style.REFERENCE,
                          label=style.FAMILY_LABEL['gpt-oss']))
    fig.legend(handles=handles, ncols=4, loc='upper left', bbox_to_anchor=(0.06, 1 - 0.6 / HEIGHT),
               frameon=False, fontsize=7.5, handlelength=1.6, columnspacing=1.4, borderaxespad=0)
    return fig, chosen


def main():
    """Args: the Stage 1 table, and optionally the output folder (default figures/)."""
    source = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else 'figures'
    cfg = load()
    gate, models = cfg['spatial']['gate'], cfg['models']
    df = load_table(source)
    fig, chosen = figure(df, models, gate)
    closed = df[(df.form == 'closed') & (df.format == chosen)]
    n = int(closed.n.max())
    missing = [models[m]['hf'].split('/')[-1] for m in models
               if chosen in models[m].get('formats', [chosen]) and m not in set(closed.model)]
    fig.suptitle('Navigation improves with model size; Qwen3 thinking reaches the gate from 4B',
                 x=0.01, y=1 - 0.04 / HEIGHT, ha='left', va='top', fontsize=10, fontweight='bold')
    fig.text(0.01, 1 - 0.27 / HEIGHT, textwrap.fill(
        f'Step-by-step shortest-path rate in {FORMAT_NAME[chosen]}, the ABCD format; n = {n} walks '
        f'per point, 95% Wilson intervals.' + (f" Not yet run: {', '.join(missing)}."
                                              if missing else ''), 125),
        ha='left', va='top', fontsize=7.5, color=style.INK_2)
    caption = (f'Step-by-step shortest-path rate in {FORMAT_NAME[chosen]} against parameters, per '
               f'family and mode; n = {n} walks per point (72 ordered start-goal pairs, twice), '
               f'whiskers are 95% Wilson intervals. gpt-oss-120b: ink diamonds, low and high '
               f'effort. Dashed line: the {gate} gate.'
               + (f" Not yet run: {', '.join(missing)}." if missing else ''))
    print(style.save(fig, 'spatial_scaling', table=closed, caption=caption, root=out))


if __name__ == '__main__':
    main()
