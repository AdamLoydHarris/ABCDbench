# -*- coding: utf-8 -*-
"""
Created on Tue Dec 1 2026

@author: aharris

Stage 2, uncapped thinking (plan 2026-12-01): rewards per 75-step session over sessions 1-20, as
small multiples: rows gpt-oss-120b high effort and Qwen3-8B thinking, columns the hint cells.
Solid: uncapped, mean over runs with a 95% CI wash; dashed: the capped twin on the same runs and
tasks (gpt-oss 8,192, Qwen 16,384); both in the family hue (gpt-oss in ink). Dotted: a random
walk on the same tasks. Each panel gives both means and the runs in which uncapped is higher.

    python -m abcdbench.plotting.fig_uncapped_rewards results/stage2_preliminary_2026-12-01.json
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
from abcdbench.plotting.fig_rewards import curve                     # noqa: E402
from abcdbench.plotting.prelim import (HINT_LABEL, HINTS, block_height, hue, label, load,  # noqa: E402
                                       title_block)
from abcdbench.plotting.uncapped import (ARMS, CAP, UNCAPPED_LABEL, mean_of, pair,  # noqa: E402
                                         run_names, runs_higher)

PANEL, FOOT, LEFT = 1.25, 0.5, 1.05              # inches
DASH, DOT = (0, (3, 2)), (0, (1, 2))


def figure(reference, cells):
    style.setup()
    walk = float(np.mean(reference['random_walk']))
    pairs = {(m, mode, h): pair(cells, m, mode, h) for m, mode in ARMS for h in HINTS}
    rewards = (lambda s: s['rewards'])                               # noqa: E731
    stats = {k: {'unc': mean_of(u, rewards)[0], 'cap': mean_of(c, rewards)[0],
                 'higher': runs_higher(u, c, rewards)} for k, (u, c) in pairs.items()}
    oss = [stats['gpt-oss-120b', 'high', h] for h in HINTS]
    higher = sum(s['higher'][0] for s in oss), sum(s['higher'][1] for s in oss)
    fold = [s['unc'] / s['cap'] for s in oss]
    title = (f'No cap: gpt-oss earns {min(fold):.0f}-{max(fold):.0f} times the rewards in '
             f'{higher[0]} of {higher[1]} runs, Qwen3 8B little more')   # <= 84 chars: 7.2 in
    subtitle = (f'Rewards per 75-step session, mean over {run_names(cells)} of each cell with a '
                f'95% CI over runs. Solid: no thinking cap (a thought ends itself or at the '
                f'window). Dashed: the same runs and tasks with a cap per move (gpt-oss 8,192 '
                f'tokens, Qwen 16,384). Dotted: a random walk on the same tasks, {walk:.2f}; an '
                f"oracle earns {np.mean(reference['oracle']):.1f}. gpt-oss high effort; Qwen3 8B "
                f'thinking with YaRN x2 when uncapped.')
    handles = [Line2D([], [], color=style.INK_2, label='no cap'),
               Line2D([], [], color=style.INK_2, ls=DASH, label='capped, same runs'),
               Line2D([], [], color=style.MUTED, ls=DOT, lw=1, label='random walk')]
    top = block_height(subtitle) + 0.2
    height = top + PANEL * len(ARMS) + FOOT
    fig, axes = plt.subplots(len(ARMS), len(HINTS), figsize=(style.FULL, height), sharex=True,
                             gridspec_kw={'hspace': 0.35, 'wspace': 0.12})
    fig.subplots_adjust(left=LEFT / style.FULL, right=0.99, top=1 - top / height,
                        bottom=FOOT / height)
    rows = []
    for i, (m, mode) in enumerate(ARMS):
        hi = max(y + (h or 0) for hint in HINTS for c in pairs[m, mode, hint]
                 for _, y, h, _ in curve(c))
        ymax = 5 * np.ceil(hi / 5)
        for j, h in enumerate(HINTS):
            ax, (u, c), st = axes[i, j], pairs[m, mode, h], stats[m, mode, h]
            ax.axhline(walk, color=style.MUTED, lw=1, ls=DOT, zorder=1)
            for key, cc, ls in (('unc', u, '-'), ('cap', c, DASH)):
                v = curve(cc)
                x, y = np.array([p[0] for p in v]), np.array([p[1] for p in v])
                half = np.array([np.nan if p[2] is None else p[2] for p in v])
                if key == 'unc':
                    ax.fill_between(x, y - half, y + half, color=hue(m), alpha=0.1, lw=0,
                                    zorder=2)
                ax.plot(x, y, color=hue(m), ls=ls, lw=style.LINE if key == 'unc' else 1.2,
                        zorder=3)
                rows += [{'model': m, 'mode': mode, 'hint': h, 'arm': key, 'session': k,
                          'mean': yy, 'ci_half': hh, 'runs': n} for k, yy, hh, n in v]
            ax.text(20.3, ymax, f"no cap {st['unc']:.1f} · capped {st['cap']:.1f}\n"
                    f"higher in {st['higher'][0]} of {st['higher'][1]} runs", ha='right',
                    va='top', fontsize=7, color=style.INK_2, linespacing=1.3)
            if i == 0:
                ax.set_title(HINT_LABEL[h], fontsize=8, color=style.INK_2, pad=6)
            if j == 0:
                ax.set_ylabel(label(m, mode, '\n'), fontsize=8, rotation=0, ha='right',
                              va='center', labelpad=8)
            ax.set_xlim(0.5, 20.5)
            ax.set_ylim(0, ymax)
            ax.set_xticks([1, 5, 10, 15, 20])
            if j:
                ax.set_yticklabels([])
            ax.tick_params(length=0)
    fig.supxlabel('Session', x=(LEFT / style.FULL + 0.99) / 2, y=0.1 / height, fontsize=9,
                  color=style.INK_2)
    title_block(fig, height, title, subtitle, handles)
    twin = pd.DataFrame(rows)
    summary = pd.DataFrame([{'model': m, 'mode': mode, 'hint': h, 'uncapped': s['unc'],
                             'capped': s['cap'], 'cap': CAP[m], 'uncapped_label': UNCAPPED_LABEL[m],
                             'runs_higher': s['higher'][0], 'runs': s['higher'][1]}
                            for (m, mode, h), s in stats.items()])
    return fig, twin, summary, walk


def main():
    """Args: the frozen Stage 2 JSON, and optionally the output folder (default
    figures/preliminary)."""
    source = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else 'figures/preliminary'
    reference, cells = load(source)
    fig, twin, summary, walk = figure(reference, cells)
    print(summary.to_string(index=False))
    caption = (f'Rewards per 75-step session over sessions 1-20 of a Stage 2 run, without a '
               f'thinking cap (solid; mean over {run_names(cells)} with a 95% CI, t over '
               f'runs) and with one (dashed; the same runs and tasks: gpt-oss-120b high effort at '
               f'8,192 tokens per move, data/stage2; Qwen3-8B thinking at 16,384, '
               f'data/stage2_cap16k). Uncapped: data/stage2_uncapped, gpt-oss in a 131,072-token '
               f'window, Qwen3-8B in a 65,536-token window with YaRN x2 (Adam, 2026-11-09 and '
               f'2026-11-10). Dotted: a uniform random walk on the same tasks (runs 0-9), '
               f'{walk:.2f}. Panel text: means over all sessions of the runs, and the runs whose '
               f'uncapped mean is higher. Source: {source}.')
    base = style.save(fig, 'stage2_uncapped_rewards', table=twin, caption=caption, root=out)
    summary.to_csv(f'{base}_summary.csv', index=False)
    print(base)


if __name__ == '__main__':
    main()
