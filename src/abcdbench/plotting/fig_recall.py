# -*- coding: utf-8 -*-
"""
Created on Mon Nov 2 2026

@author: aharris

Stage 2, supplement (LOG 2026-11-02): the long-context check. At every session end a forked probe
asks which cell gave the session's first reward; it is scored on rewarded sessions (the answer is
always A). Accuracy against the context length at the probe, in 5k-token bins, one panel per
model-mode, pooled over hint cells, with a 95% Wilson wash; bins under 10 probes are not drawn.

    python -m abcdbench.plotting.fig_recall results/stage2_preliminary_2026-11-02.json [out folder]
"""
# %%
import sys

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt                                     # noqa: E402
import numpy as np                                                   # noqa: E402
import pandas as pd                                                  # noqa: E402

from abcdbench.analysis.stage1 import wilson                         # noqa: E402
from abcdbench.plotting import style                                 # noqa: E402
from abcdbench.plotting.prelim import (HINTS, MODEL_MODES, block_height, cell, hue, label,  # noqa: E402
                                       load, runs_note, sessions, title_block)

BIN, MIN_N = 5000, 10
PANEL, FOOT, LEFT = 1.6, 0.55, 0.55              # inches


def probes(cells, m, mode):
    return [s['recall'] for h in HINTS for s in sessions(cell(cells, m, mode, h))
            if s['recall'] and s['recall']['rewarded'] and s['recall']['context']]


def binned(rows):
    out = []
    for lo in range(0, 45000, BIN):
        b = [r['correct'] for r in rows if lo <= r['context'] < lo + BIN]
        if len(b) >= MIN_N:
            out.append((lo + BIN / 2, np.mean(b), *wilson(sum(b), len(b)), len(b)))
    return out


def figure(cells):
    style.setup()
    data = {(m, mode): probes(cells, m, mode) for m, mode in MODEL_MODES}
    overall = {k: np.mean([r['correct'] for r in v]) for k, v in data.items()}
    weak = [k for k, v in overall.items() if v < 0.8]
    if not weak:
        title = 'Every model-mode recalls the first reward of a session on at least 80% of probes'
    elif weak == [('qwen3-8b', 'action'), ('qwen3-8b', 'cot')]:
        title = "Without thinking, Qwen3 8B loses the session's first reward as the context grows"
    else:
        title = (f'{len(weak)} of {len(overall)} model-modes recall the first reward on under '
                 f'80% of probes')
    subtitle = (f'At each session end: "Which cell gave your first reward this session?", scored '
                f'on rewarded sessions, against the context length at the probe in '
                f'{BIN // 1000}k-token bins, pooled over hint cells; 95% Wilson interval, bins '
                f'under {MIN_N} probes not drawn; an unparsed answer counts as not recalled. '
                f'Overall: '
                + '; '.join(f'{label(m, mode)} {overall[m, mode]:.2f} (n = {len(data[m, mode])})'
                            for m, mode in MODEL_MODES) + f'. {runs_note(cells)}')
    top = block_height(subtitle, legend=False) + 0.25
    height = top + PANEL + FOOT
    fig, axes = plt.subplots(1, len(MODEL_MODES), figsize=(style.FULL, height), sharey=True,
                             gridspec_kw={'wspace': 0.12})
    fig.subplots_adjust(left=LEFT / style.FULL, right=0.99, top=1 - top / height,
                        bottom=FOOT / height)
    for ax, (m, mode) in zip(axes, MODEL_MODES):
        v = binned(data[m, mode])
        if v:
            x = np.array([p[0] for p in v]) / 1000
            ax.fill_between(x, [p[2] for p in v], [p[3] for p in v], color=hue(m), alpha=0.1,
                            lw=0)
            ax.plot(x, [p[1] for p in v], color=hue(m), marker=style.MARKER[mode],
                    mec=style.SURFACE)
        ax.set_title(label(m, mode, '\n'), fontsize=8, color=style.INK_2, pad=6)
        ax.set_xlim(0, 42)
        ax.set_ylim(-0.02, 1.02)
        ax.set_xticks([0, 20, 40])
        ax.tick_params(length=0)
    axes[0].set_yticks([0, 0.5, 1], ['0', '0.5', '1'])
    axes[0].set_ylabel('Recalled', fontsize=8)
    fig.supxlabel('Context at the probe, thousand tokens', x=(LEFT / style.FULL + 0.99) / 2,
                  y=0.04 / height, fontsize=8, color=style.INK_2)
    title_block(fig, height, title, subtitle)
    twin = pd.DataFrame([{'model': m, 'mode': mode, 'context_mid': p[0], 'recalled': p[1],
                          'ci_lo': p[2], 'ci_hi': p[3], 'n': p[4]}
                         for (m, mode), rows in data.items() for p in binned(rows)])
    return fig, twin


def main():
    """Args: the frozen Stage 2 JSON, and optionally the output folder (default
    figures/preliminary)."""
    source = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else 'figures/preliminary'
    _, cells = load(source)
    fig, twin = figure(cells)
    caption = (f'Long-context check, Stage 2. The recall probe at every session end ("Which cell '
               f'gave your first reward this session?", answered in the run\'s mode) scored on '
               f'rewarded sessions, against the prompt length of the probe, {BIN // 1000}k-token '
               f'bins, pooled over H1, H1 + hypotheses and H3, with 95% Wilson intervals; bins '
               f'under {MIN_N} probes are not drawn. {runs_note(cells)} Source: {source}.')
    print(style.save(fig, 'stage2_recall', table=twin, caption=caption, root=out))


if __name__ == '__main__':
    main()
