# -*- coding: utf-8 -*-
"""
Created on Mon Nov 2 2026

@author: aharris

Stage 2, preliminary (LOG 2026-11-02): rewards per 75-step session over sessions 1-20, mean over
runs with a 95% CI wash, as small multiples: one row per model-mode, one column per hint cell.
Family hue; gpt-oss-120b in ink. The dashed line is a random walk on the same tasks; the
rule-knower and the oracle, far above every cell, are given in the subtitle.

    python -m abcdbench.plotting.fig_rewards results/stage2_preliminary_2026-11-02.json [out folder]
"""
# %%
import sys

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt                                     # noqa: E402
import numpy as np                                                   # noqa: E402
import pandas as pd                                                  # noqa: E402

from abcdbench.plotting import style                                 # noqa: E402
from abcdbench.analysis.measures import ci95_half                   # noqa: E402
from abcdbench.plotting.prelim import (HINT_LABEL, HINTS, MODEL_MODES, block_height, cell,  # noqa: E402
                                       hue, label, load, runs_note, sessions, title_block)

PANEL, FOOT, LEFT = 0.95, 0.5, 1.05              # inches: panel height, bottom and left margins


def curve(c):
    """Per session: mean over runs, 95% CI half-width (None with one run), and n runs."""
    by = {}
    for s in sessions(c):
        by.setdefault(s['session'], []).append(s['rewards'])
    out = []
    for k in sorted(by):
        x = np.array(by[k], float)
        half = ci95_half(x) if len(x) > 1 else None
        out.append((k, x.mean(), half, len(x)))
    return out


def figure(reference, cells):
    style.setup()
    walk = float(np.mean(reference['random_walk']))
    curves = {(m, mode, h): curve(cell(cells, m, mode, h)) for m, mode in MODEL_MODES
              for h in HINTS}
    means = {k: np.mean([s['rewards'] for s in sessions(cell(cells, *k))]) for k in curves}
    told = [k for k in means if k[2] != 'H3']
    above = [k for k in told if means[k] > walk]
    title = ('Told only that a rule exists, no model-mode collects more rewards than a random walk'
             if not above else f'Told only that a rule exists, {len(above)} of {len(told)} cells '
             f'beat a random walk')
    subtitle = (f'Rewards per 75-step session, mean over runs with a 95% CI; each panel also gives '
                f'the mean of all its sessions. Dashed: a random walk '
                f'on the same tasks, {walk:.2f}. A rule-knower that searches for the four '
                f"locations earns {np.mean(reference['rule_knower']):.1f}, an oracle "
                f"{np.mean(reference['oracle']):.1f}. {runs_note(cells)}")
    top = block_height(subtitle, legend=False) + 0.2
    height = top + PANEL * len(MODEL_MODES) + FOOT
    fig, axes = plt.subplots(len(MODEL_MODES), len(HINTS), figsize=(style.FULL, height),
                             sharex=True, sharey=True, gridspec_kw={'hspace': 0.3,
                                                                    'wspace': 0.08})
    fig.subplots_adjust(left=LEFT / style.FULL, right=0.99, top=1 - top / height,
                        bottom=FOOT / height)
    hi = max(m + (h or 0) for v in curves.values() for _, m, h, _ in v)
    for i, (m, mode) in enumerate(MODEL_MODES):
        for j, h in enumerate(HINTS):
            ax, v = axes[i, j], curves[m, mode, h]
            ax.axhline(walk, color=style.MUTED, lw=0.75, ls=(0, (4, 3)), zorder=1)
            if v:
                x, y = np.array([p[0] for p in v]), np.array([p[1] for p in v])
                half = np.array([np.nan if p[2] is None else p[2] for p in v])
                ax.fill_between(x, y - half, y + half, color=hue(m), alpha=0.1, lw=0, zorder=2)
                ax.plot(x, y, color=hue(m), zorder=3)
                ax.text(20.3, 5 * np.ceil(hi / 5), f'mean {means[m, mode, h]:.1f}', ha='right',
                        va='top', fontsize=7, color=style.INK_2)
            if i == 0:
                ax.set_title(HINT_LABEL[h], fontsize=8, color=style.INK_2, pad=6)
            if j == 0:
                ax.set_ylabel(label(m, mode, '\n'), fontsize=8, rotation=0, ha='right',
                              va='center', labelpad=8)
            ax.set_xlim(0.5, 20.5)
            ax.set_ylim(0, 5 * np.ceil(hi / 5))
            ax.set_xticks([1, 5, 10, 15, 20])
            ax.tick_params(length=0)
    axes[0, 0].text(20.5, walk, 'random walk', ha='right', va='bottom', fontsize=7,
                    color=style.MUTED)
    fig.supxlabel('Session', x=(LEFT / style.FULL + 0.99) / 2, y=0.1 / height, fontsize=9,
                  color=style.INK_2)
    title_block(fig, height, title, subtitle)
    twin = pd.DataFrame([{'model': m, 'mode': mode, 'hint': h, 'session': k, 'mean': y,
                          'ci_half': half, 'runs': n}
                         for (m, mode, h), v in curves.items() for k, y, half, n in v])
    return fig, twin, walk


def main():
    """Args: the frozen Stage 2 JSON, and optionally the output folder (default
    figures/preliminary)."""
    source = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else 'figures/preliminary'
    reference, cells = load(source)
    fig, twin, walk = figure(reference, cells)
    caption = (f'Rewards per 75-step session over sessions 1-20 of a Stage 2 run (Qwen3-8B, row '
               f'and column format, RESTATE prompts), mean over runs with a 95% CI (t over '
               f'runs), one row per model-mode and one column per hint cell. Dashed line: a '
               f'uniform random walk on the same tasks (runs 0-9), {walk:.2f}. Qwen3-8B thinking '
               f'at the 16,384 cap; gpt-oss high runs 0-4 at 8,192. {runs_note(cells)} '
               f'Source: {source}.')
    print(style.save(fig, 'stage2_rewards', table=twin, caption=caption, root=out))


if __name__ == '__main__':
    main()
