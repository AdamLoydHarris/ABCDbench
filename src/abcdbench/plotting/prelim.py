# -*- coding: utf-8 -*-
"""
Created on Mon Nov 2 2026

@author: aharris

Shared pieces of the Stage 2 preliminary figures (LOG 2026-11-02), which read the frozen JSON of
analysis/stage2.py: the cells in display order, their labels and hues, the per-session records,
and the title block (title, wrapped subtitle, legend row) used by every figure in the set.
Qwen3-8B thinking is read at the 16,384 cap; the 8,192 runs are only drawn by fig_budget.
"""
# %%
import json
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt

from abcdbench.plotting import style
from abcdbench.plotting.fig_spatial import MODE_LABEL

MODEL_MODES = [('qwen3-8b', 'action'), ('qwen3-8b', 'cot'), ('qwen3-8b', 'thinking'),
               ('gpt-oss-120b', 'low'), ('gpt-oss-120b', 'high')]
HINTS = ('H1', 'H1+hyp', 'H3')
HINT_LABEL = {'H1': 'H1: told there is a rule', 'H1+hyp': 'H1, with its past hypotheses',
              'H3': 'H3: told the rule'}
LINE = 0.135                                     # inches per subtitle line at 7.5 pt
WRAP = 125                                       # subtitle characters per line at full width


def load(path):
    """{'reference': {agent: [[rewards per session] per run]}, 'cells': {(model, mode, hint, cap):
    cell}}; the default cap of a thinking cell is 16,384."""
    data = json.loads(Path(path).read_text())
    cells = {(c['model'], c['mode'], c['hint'], c['cap']): c for c in data['cells']}
    return data['reference'], cells


def cell(cells, model, mode, hint, cap=None):
    """The default cap of a thinking cell is 16,384 and of gpt-oss high 8,192; cap='uncapped'
    gives the uncapped runs (2026-12-01)."""
    if cap is None:
        cap = 16384 if mode == 'thinking' else 8192 if mode == 'high' else None
    return cells.get((model, mode, hint, cap))


def sessions(c):
    """Every complete session of a cell, tagged with its run."""
    return [{**s, 'run': r['run']} for r in c['runs'] for s in r['sessions']] if c else []


def label(model, mode, sep=' · '):
    name = 'Qwen3 8B' if model.startswith('qwen3') else 'gpt-oss-120b'
    return f'{name}{sep}{MODE_LABEL[mode]}'


def hue(model):
    return style.FAMILY['qwen3'] if model.startswith('qwen3') else style.REFERENCE


def runs_note(cells, n_sessions=20):
    """Subtitle sentence: runs read per cell, and the partial cells: their complete runs, and the
    complete sessions of the runs that stopped early. (Until 2026-11-05 it said 'N runs started,
    up to session k', which read as if every run reached session k once lane 0 was cancelled.)"""
    partial = []
    for c in cells.values():
        if not c['partial'] or (c['mode'] == 'thinking' and c['cap'] == 8192) \
                or c['cap'] == 'uncapped':                  # the uncapped figures say their own
            continue
        cut = sorted(len(r['sessions']) for r in c['runs'] if 0 < len(r['sessions']) < n_sessions)
        partial.append(f"{label(c['model'], c['mode'])} {c['hint']}, {c['runs_complete']} of "
                       f"{c['runs_planned']} runs complete"
                       + (f" and {len(cut)} stopped after {cut[0]}-{cut[-1]} sessions" if cut else ''))
    return ('10 runs per cell; Qwen3-8B thinking 4; gpt-oss high runs 0-4.'
            + (f" Partial: {'; '.join(partial)}." if partial else ''))


HINT_ROW = {'H1': 'H1', 'H1+hyp': 'H1 + past hypotheses', 'H3': 'H3, rule told'}
ROWS = [(m, mode, h) for m, mode in MODEL_MODES for h in (None,) + HINTS]


def label_rows(ax):
    """Row labels for ROWS on a y axis spanning -0.5 to len(ROWS) - 0.5: a bold model-mode header,
    then one row per hint cell, with a rail in the model's hue beside each block."""
    ax.set_yticks(range(len(ROWS)), [label(m, mode) if h is None else HINT_ROW[h]
                                     for m, mode, h in ROWS])
    ax.set_ylim(len(ROWS) - 0.5, -0.5)
    ax.tick_params(axis='y', pad=7)
    width = ax.get_position().width * ax.figure.get_figwidth()
    for i, (tick, (m, mode, h)) in enumerate(zip(ax.get_yticklabels(), ROWS)):
        if h is None:
            tick.set_fontweight('bold')
            tick.set_color(style.INK)
            ax.add_patch(plt.Rectangle((-0.056 / width, 1 - (i + 1 + len(HINTS)) / len(ROWS)),
                                       0.019 / width, len(HINTS) / len(ROWS),
                                       transform=ax.transAxes, color=hue(m), clip_on=False))


def title_block(fig, height, title, subtitle, handles=None, ncols=3):
    """Title, wrapped subtitle and an optional legend row, at fixed inches from the top. Returns
    the inches the block takes."""
    lines = textwrap.wrap(subtitle, WRAP)
    fig.suptitle(title, x=0.01, y=1 - 0.04 / height, ha='left', va='top', fontsize=10,
                 fontweight='bold')
    fig.text(0.01, 1 - 0.27 / height, '\n'.join(lines), ha='left', va='top', fontsize=7.5,
             color=style.INK_2)
    if handles:
        fig.legend(handles=handles, ncols=ncols, loc='upper left', frameon=False, fontsize=7.5,
                   bbox_to_anchor=(0.01, 1 - (0.35 + LINE * len(lines)) / height),
                   borderaxespad=0, handletextpad=0.4, columnspacing=1.6)
    return block_height(subtitle, bool(handles))


def block_height(subtitle, legend=True):
    return 0.27 + LINE * len(textwrap.wrap(subtitle, WRAP)) + (0.45 if legend else 0.2)
