# -*- coding: utf-8 -*-
"""
Created on Mon Nov 2 2026

@author: aharris

Stage 2, methods (LOG 2026-10-30, 2026-10-31, 2026-11-02): the thinking budget. Top: the share of
moves whose thinking was cut at the cap, per session, one panel per hint cell, for gpt-oss-120b
high effort at 8,192 and Qwen3-8B thinking at 8,192 (stopped 2026-10-30) and 16,384; dashed =
8,192, solid = 16,384, in the family hue. Bottom: wall bumps per move on finished moves (hollow)
and cut moves (filled). Pooled over runs; complete sessions only. Since 2026-12-01 also the
no-cap arms (dotted; data/stage2_uncapped runs 0-3), where a cut is a thought that reached the
window.

    python -m abcdbench.plotting.fig_budget results/stage2_preliminary_2026-11-02.json [out folder]
"""
# %%
import sys

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt                                     # noqa: E402
import numpy as np                                                   # noqa: E402
import pandas as pd                                                  # noqa: E402
from matplotlib.lines import Line2D                                  # noqa: E402

from abcdbench.plotting import style                                 # noqa: E402
from abcdbench.plotting.prelim import (HINT_ROW, HINTS, block_height, hue, load, sessions,  # noqa: E402
                                       title_block)

# Top panels are about 1.3 in wide: 'H1 + past hypotheses' ran into the next title (2026-11-05).
PANEL_TITLE = {'H1': 'H1', 'H1+hyp': 'H1 + hypotheses', 'H3': 'H3, rule told'}

ARMS = [('gpt-oss-120b', 'high', 8192, 'gpt-oss-120b high effort, 8,192'),
        ('gpt-oss-120b', 'high', 'uncapped', 'gpt-oss-120b high effort, no cap'),
        ('qwen3-8b', 'thinking', 8192, 'Qwen3 8B thinking, 8,192'),
        ('qwen3-8b', 'thinking', 16384, 'Qwen3 8B thinking, 16,384'),
        ('qwen3-8b', 'thinking', 'uncapped', 'Qwen3 8B thinking, no cap')]
DASH = {8192: (0, (3, 2)), 16384: '-', 'uncapped': (0, (1, 1.5))}   # no-cap arms: 2026-12-01
PANEL, ROW, FOOT, LEFT = 1.25, 0.2, 0.5, 1.9      # inches


def per_session(c):
    by = {}
    for s in sessions(c):
        steps, cut = by.get(s['session'], (0, 0))
        by[s['session']] = (steps + s['steps'], cut + s['cut'])
    return [(k, cut / steps) for k, (steps, cut) in sorted(by.items())]


def bumps(c):
    ss = sessions(c)
    cut, fin = sum(s['cut'] for s in ss), sum(s['steps'] - s['cut'] for s in ss)
    return {'n_cut': cut, 'n_finished': fin,
            'cut': sum(s['bumps_cut'] for s in ss) / cut if cut else np.nan,
            'finished': sum(s['bumps_finished'] for s in ss) / fin if fin else np.nan}


def figure(cells):
    style.setup()
    rows = [(arm, h) for arm in ARMS for h in (None,) + HINTS]
    data = {(arm, h): cells.get((arm[0], arm[1], h, arm[2])) for arm in ARMS for h in HINTS}
    b = {k: bumps(c) for k, c in data.items()}
    oss = [sessions(c) for (arm, _), c in data.items() if arm[0] == 'gpt-oss-120b'
           and arm[2] == 8192]
    ss = [s for x in oss for s in x]
    share = sum(s['cut'] for s in ss) / sum(s['steps'] for s in ss)
    free = [s for (arm, _), c in data.items() if arm[0] == 'gpt-oss-120b'
            and arm[2] == 'uncapped' for s in sessions(c)]
    # guard: freezes before 2026-12-01 have no uncapped arm (neon audit 2026-12-01, 2.3)
    free_cut = sum(s['cut'] for s in free) / sum(s['steps'] for s in free) if free else None
    loops = [sum(s['loops'] for s in sessions(c)) / sum(s['cut'] for s in sessions(c))
             for (arm, _), c in data.items() if arm[0] == 'qwen3-8b' and arm[2] == 'uncapped'
             and sum(s['cut'] for s in sessions(c))]
    loop_text = (f'{min(loops):.0%}-{max(loops):.0%} of cuts are repetition loops' if loops
                 else 'cuts are mostly repetition loops')
    title = (f'Capped at 8,192, gpt-oss is cut on {share:.0%} of moves; with no cap it finishes '
             f'{1 - free_cut:.2%}' if free_cut is not None else
             f'Capped at 8,192, gpt-oss is cut on {share:.0%} of moves')  # <= 84 chars: 7.2 in
    subtitle = ('Top: share of moves whose thinking was cut, per session, pooled over runs: at the '
                'cap, or with no cap at the window (131,072 tokens for gpt-oss; 65,536 for Qwen '
                f'with YaRN x2, where {loop_text}). Bottom: wall bumps per move '
                'on moves whose thinking finished and on cut moves. gpt-oss high runs 0-4 capped, '
                '0-3 with no cap; Qwen3-8B thinking 4 runs per arm, the 8,192 runs stopped on 30 '
                'Oct (sessions 6-15 reached). The late rise at 16,384 is the 40,960-token window '
                'shrinking the budget, not longer thoughts.')
    handles = [Line2D([], [], color=hue(arm[0]), ls=DASH[arm[2]], label=arm[3]) for arm in ARMS]
    top = block_height(subtitle) + 0.35            # two legend rows (5 arms, 2026-12-01)
    mid = 0.6
    height = top + PANEL + mid + ROW * len(rows) + FOOT
    fig = plt.figure(figsize=(style.FULL, height))
    grid = fig.add_gridspec(2, 3, height_ratios=[PANEL, ROW * len(rows)], hspace=mid / (
        (PANEL + ROW * len(rows)) / 2), wspace=0.08, left=LEFT / style.FULL, right=0.82,
                            top=1 - top / height, bottom=FOOT / height)
    tops = [fig.add_subplot(grid[0, j]) for j in range(3)]
    for j, (ax, h) in enumerate(zip(tops, HINTS)):
        for arm in ARMS:
            v = per_session(data[arm, h])
            if v:
                ax.plot([x for x, _ in v], [y for _, y in v], color=hue(arm[0]),
                        ls=DASH[arm[2]], lw=style.LINE)
        ax.set_title(PANEL_TITLE[h], fontsize=8, color=style.INK_2, pad=6)
        ax.set_xlim(0.5, 20.5)
        ax.set_ylim(-0.02, 1.02)
        ax.set_xticks([1, 5, 10, 15, 20])
        ax.set_yticks([0, 0.5, 1], ['0', '0.5', '1'] if j == 0 else [])
        ax.set_xlabel('Session', fontsize=8)
        ax.tick_params(length=0)
    tops[0].set_ylabel('Moves cut', fontsize=8)
    bx = fig.add_subplot(grid[1, :])
    for i, (arm, h) in enumerate(rows):
        if h is None:
            continue
        v, c = b[arm, h], hue(arm[0])
        if v['n_cut'] or v['n_finished']:
            if v['n_cut'] >= 10:
                bx.plot([v['finished'], v['cut']], [i, i], color=style.GRID, lw=1.5, zorder=2)
            bx.plot([v['finished']], [i], ls='', marker='o', mfc=style.SURFACE, mec=c, mew=1.5,
                    zorder=3)
            if v['n_cut'] >= 10:                 # one cut move is not a rate (no-cap gpt-oss H3)
                bx.plot([v['cut']], [i], ls='', marker='o', mfc=c, mec=c, mew=1.5, zorder=4)
        bx.text(1.01, i, f"{v['n_cut']:,} cut · {v['n_finished']:,} finished", va='center',
                fontsize=7, color=style.INK_2, transform=bx.get_yaxis_transform())
    bx.set_yticks(range(len(rows)), [arm[3] if h is None else HINT_ROW[h] for arm, h in rows])
    for tick, (_, h) in zip(bx.get_yticklabels(), rows):
        if h is None:
            tick.set_fontweight('bold')
            tick.set_color(style.INK)
    bx.set_ylim(len(rows) - 0.5, -0.5)
    most = max(x for v in b.values() for x in (v['cut'], v['finished']) if np.isfinite(x))
    bx.set_xlim(-0.02, max(0.72, most + 0.05))
    bx.grid(axis='x')
    bx.grid(axis='y', visible=False)
    bx.spines['left'].set_visible(False)
    bx.set_xlabel('Wall bumps per move: finished (hollow) and cut (filled; drawn from 10 cut moves)',
                  fontsize=8)
    bx.tick_params(length=0)
    title_block(fig, height, title, subtitle, handles)
    twin = pd.DataFrame([{'model': arm[0], 'mode': arm[1], 'cap': arm[2], 'hint': h, **b[arm, h],
                          'cut_by_session': per_session(data[arm, h])}
                         for arm in ARMS for h in HINTS])
    return fig, twin


def main():
    """Args: the frozen Stage 2 JSON, and optionally the output folder (default
    figures/preliminary)."""
    source = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else 'figures/preliminary'
    _, cells = load(source)
    fig, twin = figure(cells)
    caption = ('Thinking budget, Stage 2. Top: share of moves whose thinking reached the cap and '
               'was cut (then answered after the forced "Answer:" cue), per session, pooled over '
               'runs, complete sessions only. Bottom: wall bumps per move (a move into the maze '
               'edge, no change of cell) on finished and on cut moves. gpt-oss-120b high effort '
               'runs 0-4 at 8,192 (Adam, 2026-10-30: kept; 2026-11-02: stopped after runs 0-4); '
               'Qwen3-8B thinking 4 runs at 8,192, stopped on 2026-10-30, and 4 runs at 16,384 '
               '(Adam, 2026-10-30). The 40,960-token window shrinks the 16,384 budget late in a '
               'run (window_clip). No cap (dotted; data/stage2_uncapped, runs 0-3; Adam, '
               '2026-11-09/10): gpt-oss in a 131,072-token window, Qwen3-8B in 65,536 with YaRN '
               'x2; a cut is a thought that reached the window, for Qwen nearly always a '
               'repetition loop (93-100% by cell; data/diag/loop_vs_play: 2026-12-03 LOG). '
               f'Source: {source}.')
    print(style.save(fig, 'stage2_budget', table=twin, caption=caption, root=out))


if __name__ == '__main__':
    main()
