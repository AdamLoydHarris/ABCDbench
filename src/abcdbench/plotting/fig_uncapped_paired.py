# -*- coding: utf-8 -*-
"""
@author: aharris

Stage 2, uncapped thinking: each measure with and without the thinking cap, on
the same runs and tasks, as dumbbells (capped hollow -> uncapped filled, family hue; gpt-oss in
ink). Rows: gpt-oss-120b high effort and Qwen3-8B thinking x H1, H1+hyp, H3. Columns:
  rewards per session; wall bumps per move (all moves: what the agent did, cut or not; fig_budget
  splits finished from cut); verbal zero-shot, P(says A after D) - mean P(says A after B, C) over
  sessions with trial 1 complete; predictions naming the true next goal; right predictions then
  reached by a shortest path; recall of the session's first reward cell (rewarded sessions).
Groups of fewer than MIN_N are not drawn (the table twin keeps every n).

    python -m abcdbench.plotting.fig_uncapped_paired results/stage2_preliminary_2026-12-01.json
"""
# %%
import sys

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt                                     # noqa: E402
import numpy as np                                                   # noqa: E402
import pandas as pd                                                  # noqa: E402
from matplotlib.lines import Line2D                                  # noqa: E402

from abcdbench.plotting import fig_say_do, fig_verbal_zero_shot, style   # noqa: E402
from abcdbench.plotting.prelim import (HINT_ROW, HINTS, block_height, hue, label, sessions,  # noqa: E402
                                       load, title_block)
from abcdbench.plotting.uncapped import ARMS, CAP, mean_of, pair, run_names   # noqa: E402

ROW, FOOT, LEFT = 0.22, 0.55, 1.6                # inches
MIN_N = 10
ROWS = [(m, mode, h) for m, mode in ARMS for h in (None,) + HINTS]


def measures(c):
    """{measure: (value, n)} for one cell."""
    ss = sessions(c)
    steps = sum(s['steps'] for s in ss)
    verbal, say = fig_verbal_zero_shot.stats(c), fig_say_do.stats(c)
    recall = [s['recall']['correct'] for s in ss if s['recall'] and s['recall']['rewarded']]
    return {'rewards': mean_of(c, lambda s: s['rewards']),
            'bumps': (sum(s['bumps_cut'] + s['bumps_finished'] for s in ss) / steps, steps),
            'verbal': (verbal['DA'] - verbal['return'], verbal['n']),
            'accuracy': (say['accuracy'], say['n']),
            'right_reached': (say['right'], say['n_right']),
            'recall': (float(np.mean(recall)) if recall else np.nan, len(recall))}


COLUMNS = [('rewards', 'Rewards\nper session', None),             # 3 short lines: the panels
           ('bumps', 'Wall bumps\nper move', (0, 0.6)),             # are about 0.85 in wide
           ('verbal', 'Says A after D,\nminus after\nB and C', (-1, 1)),
           ('accuracy', 'Predictions\nnaming the\nnext goal', (0, 1)),
           ('right_reached', 'Right\npredictions\nreached', (0, 1)),
           ('recall', 'Recall of\nthe first\nreward cell', (0, 1))]


def figure(cells):
    style.setup()
    st = {}
    for m, mode in ARMS:
        for h in HINTS:
            u, c = pair(cells, m, mode, h)
            st[m, mode, h] = {'uncapped': measures(u), 'capped': measures(c)}
    oss = [st['gpt-oss-120b', 'high', h] for h in HINTS]
    bump = {arm: np.mean([x[arm]['bumps'][0] for x in oss]) for arm in ('capped', 'uncapped')}
    title = (f'No cap: gpt-oss hits walls on {bump["uncapped"]:.0%} of moves, not '
             f'{bump["capped"]:.0%}; Qwen3 8B changes little')       # <= 84 chars: 7.2 in
    runs = run_names(cells)
    runs = runs[0].upper() + runs[1:]                   # 'Runs 0-4 ...'
    subtitle = (f'Each measure on the same runs and tasks with a thinking cap (hollow; gpt-oss '
                f'8,192, Qwen3 8B 16,384) and without (filled). Verbal: P(the prediction after '
                f'the first D reward is A) minus the mean for B and C, over sessions with trial 1 '
                f'complete; 0 = no preference for A. Predictions are forked probes after every '
                f'reward. Groups under {MIN_N} are not drawn. {runs} per cell.')
    handles = [Line2D([], [], ls='', marker='o', mfc=style.SURFACE, mec=style.INK_2, mew=1.5,
                      label='capped'),
               Line2D([], [], ls='', marker='o', mfc=style.INK_2, mec=style.INK_2,
                      label='no cap')]
    top = block_height(subtitle) + 0.55            # three-line column titles
    height = top + ROW * len(ROWS) + FOOT
    fig, axes = plt.subplots(1, len(COLUMNS), figsize=(style.FULL, height), sharey=True,
                             gridspec_kw={'wspace': 0.22})
    fig.subplots_adjust(left=LEFT / style.FULL, right=0.99, top=1 - top / height,
                        bottom=FOOT / height)
    hi = max(v[arm]['rewards'][0] for v in st.values() for arm in v)
    for ax, (key, name, lim) in zip(axes, COLUMNS):
        for i, (m, mode, h) in enumerate(ROWS):
            if h is None:
                continue
            v, c = st[m, mode, h], hue(m)
            pts = {arm: v[arm][key] for arm in ('capped', 'uncapped')}
            ok = {arm: x for arm, (x, n) in pts.items() if n >= MIN_N and np.isfinite(x)}
            if len(ok) == 2:
                ax.plot([ok['capped'], ok['uncapped']], [i, i], color=style.GRID, lw=1.5,
                        zorder=2)
            if 'capped' in ok:
                ax.plot([ok['capped']], [i], ls='', marker='o', mfc=style.SURFACE, mec=c,
                        mew=1.5, zorder=3, clip_on=False)
            if 'uncapped' in ok:
                ax.plot([ok['uncapped']], [i], ls='', marker='o', mfc=c, mec=style.SURFACE,
                        zorder=4, clip_on=False)
        if key == 'verbal':
            ax.axvline(0, color=style.MUTED, lw=0.75, zorder=1)
        if key == 'accuracy':
            ax.axvline(1 / 8, color=style.MUTED, lw=0.75, ls=(0, (4, 3)), zorder=1)
        ax.set_xlim(*(lim or (0, 5 * np.ceil(hi / 5))))
        if lim == (0, 1):
            ax.set_xticks([0, 0.5, 1], ['0', '0.5', '1'])
        elif lim == (-1, 1):
            ax.set_xticks([-1, 0, 1], ['-1', '0', '1'])
        elif lim == (0, 0.6):
            ax.set_xticks([0, 0.3, 0.6], ['0', '0.3', '0.6'])
        ax.set_title(name, fontsize=7.5, color=style.INK_2, pad=5, loc='left')
        ax.grid(axis='x')
        ax.grid(axis='y', visible=False)
        ax.spines['left'].set_visible(False)
        ax.tick_params(length=0, labelsize=7)
    ax = axes[0]
    ax.set_yticks(range(len(ROWS)), [label(m, mode) if h is None else HINT_ROW[h]
                                     for m, mode, h in ROWS])
    ax.set_ylim(len(ROWS) - 0.5, -0.5)
    for tick, (m, mode, h) in zip(ax.get_yticklabels(), ROWS):
        if h is None:
            tick.set_fontweight('bold')
            tick.set_color(style.INK)
    title_block(fig, height, title, subtitle, handles, ncols=2)
    twin = pd.DataFrame([{'model': m, 'mode': mode, 'hint': h, 'arm': arm,
                          'cap': CAP[m] if arm == 'capped' else 'none',
                          **{f'{k}': x for k, (x, _) in v[arm].items()},
                          **{f'n_{k}': n for k, (_, n) in v[arm].items()}}
                         for (m, mode, h), v in st.items() for arm in ('capped', 'uncapped')])
    return fig, twin


def main():
    """Args: the frozen Stage 2 JSON, and optionally the output folder (default
    figures/preliminary)."""
    source = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else 'figures/preliminary'
    _, cells = load(source)
    fig, twin = figure(cells)
    print(twin.to_string(index=False))
    caption = (f'Stage 2 measures with a thinking cap per move (hollow: gpt-oss-120b high effort '
               f'at 8,192 tokens, data/stage2; Qwen3-8B thinking at 16,384, data/stage2_cap16k) '
               f'and without (filled: data/stage2_uncapped; gpt-oss 131,072-token window, Qwen3-8B '
               f'65,536 with YaRN x2), on the same runs and tasks ({run_names(cells)}). Rewards per '
               f'75-step session; wall bumps per move over all moves; verbal zero-shot = P(the '
               f'prediction after the trial-1 D reward names A) minus the mean of the same after B '
               f'and C, sessions with trial 1 complete (score.verbal_first_trial); share of '
               f'predictions naming the true next goal, dashed 1/8; share of right predictions '
               f'reached next by a shortest path (predictions of the cell just rewarded left out; '
               f'score.belief_consistency); recall-probe accuracy on rewarded sessions. Groups '
               f'under {MIN_N} not drawn; n in the table. Source: {source}.')
    print(style.save(fig, 'stage2_uncapped_paired', table=twin, caption=caption, root=out))


if __name__ == '__main__':
    main()
