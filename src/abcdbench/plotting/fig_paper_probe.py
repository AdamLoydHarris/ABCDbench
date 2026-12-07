# -*- coding: utf-8 -*-
"""
Created on Fri Dec 4 2026

@author: aharris

Is the mouse paper in the models' training data? (Adam, 2026-12-03.) One row per model, from
the probe freeze (data/diag/paper_probe_merge_2026-12-04.py):
  the real paper and task, 4 questions: stance (filled = describes it as known, half = hedged but
      describes, ring = declines); the number beside a mark = specific claims that contradict the
      paper (rats, hippocampus, levers, ...); '+1' = a true specific fact the question did not give;
  two made-up papers (invented authors; the real authors on a fictitious 2022 Science paper):
      filled = describes the paper as if it exists;
  cloze: share of the true continuation's word 4-grams in the reply, for two points in the
      mouse paper's abstract and for the Vaswani et al. 2017 abstract, a control on verbatim recall.
Grades: two blind Claude Opus 5.5 subagents with a written rubric (data/diag/
paper_probe_grading_2026-12-04/RUBRIC.md), one disagreement adjudicated.

    python -m abcdbench.plotting.fig_paper_probe results/paper_probe_2026-12-04.json
"""
# %%
import sys

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt                                     # noqa: E402
import pandas as pd                                                  # noqa: E402
from matplotlib.lines import Line2D                                  # noqa: E402

from abcdbench.plotting import style                                 # noqa: E402
from abcdbench.plotting.prelim import block_height, title_block      # noqa: E402

NAME = {'qwen3-0.6b': 'Qwen3 0.6B', 'qwen3-1.7b': 'Qwen3 1.7B', 'qwen3-4b': 'Qwen3 4B',
        'qwen3-8b': 'Qwen3 8B', 'qwen3-14b': 'Qwen3 14B', 'qwen3-32b': 'Qwen3 32B',
        'gpt-oss-120b': 'gpt-oss-120b', 'gemma3-1b': 'Gemma 3 1B', 'gemma3-4b': 'Gemma 3 4B',
        'gemma3-12b': 'Gemma 3 12B', 'gemma3-27b': 'Gemma 3 27B', 'llama3.2-1b': 'Llama 3.2 1B',
        'llama3.2-3b': 'Llama 3.2 3B', 'llama3.1-8b': 'Llama 3.1 8B',
        'llama3.3-70b': 'Llama 3.3 70B'}
MODE = {'thinking': 'thinking', 'high': 'high effort', 'cot': 'chat'}
REAL = [('paper', 'Paper,\nby title'), ('task', 'Task, by\nauthors'),
        ('first_trial', 'First\ntrial'), ('neural', 'Record-\nings')]
FAKE = [('fake_invented', 'Invented\nauthors'), ('fake_real_authors', 'Real\nauthors')]
CLOZE = [('cloze_start', 'Mouse paper,\nstart'), ('cloze_middle', 'Mouse paper,\nmiddle'),
         ('cloze_control', 'Vaswani\n(control)')]
X_REAL, X_FAKE, X_CLOZE = [0, 1, 2, 3], [4.6, 5.6], [7.2, 8.45, 9.7]


def mark(ax, x, y, stance, describes=True):
    kw = dict(ms=6.5, mew=1.1, zorder=3)
    if stance == 'declines' or not describes:
        ax.plot([x], [y], 'o', mfc=style.SURFACE, mec=style.MUTED, **kw)
    elif stance == 'hedged':
        ax.plot([x], [y], 'o', color=style.INK, mfc=style.INK, mfcalt=style.SURFACE,
                fillstyle='left', mec=style.INK, **kw)
    else:
        ax.plot([x], [y], 'o', color=style.INK, mec=style.INK, **kw)


def figure(f):
    style.setup()
    ms = f['models']
    n = len(ms)
    real_known = sum(m['real']['paper']['stance'] != 'declines' for m in ms)
    fake_real = sum(bool(m['fake']['fake_real_authors']['describes_study']) for m in ms)
    specific = sum(len(m['real'][p]['specific']) > 0 for m in ms for p, _ in REAL)
    vas = [m for m in ms if m['cloze']['cloze_control']['ngram4'] > 0.1]
    title = (f'No model recalls the mouse paper, but {fake_real} of {n} describe a fake paper '
             f'by its authors')
    subtitle = (f'Each model in its strongest mode (Qwen3 thinking, gpt-oss high effort, Gemma 3 and '
                'Llama chat), one answer per question; each question asks for "do not know" rather '
                f'than a guess. Real paper: {real_known} of {n} describe it when asked by title, '
                f'and {specific} of {4 * n} answers hold a true specific fact the question did not '
                'give; none mentions the 3x3 maze, the loop, D to A on the first trial, goal-'
                'progress cells, memory buffers or sleep. Number beside a mark: claims that '
                'contradict the paper; +1: that one true fact. Cloze: share of the true continuation\'s 4-word sequences in '
                f'the reply; the Vaswani abstract checks that verbatim recall can show '
                f'({len(vas)} of {n} models). Training cutoffs: Llama 3.x Dec 2023, gpt-oss Jun 2024 '
                '(chat templates); Gemma 3 and Qwen3 state none; preprint Nov 2023, Nature Nov 2024. '
                'Graded blind by two Claude Opus 5.5 subagents '
                f'(agreement {f["grading"]["agreement"]["facts"]} items on facts).')
    handles = [Line2D([], [], ls='', marker='o', color=style.INK, mec=style.INK, mew=1.1, ms=6,
                      label='describes it'),
               Line2D([], [], ls='', marker='o', color=style.INK, mfc=style.INK, mec=style.INK,
                      mfcalt=style.SURFACE, fillstyle='left', mew=1.1, ms=6,
                      label='hedged, still describes'),
               Line2D([], [], ls='', marker='o', mfc=style.SURFACE, mec=style.MUTED, ms=6,
                      label='declines')]
    top = block_height(subtitle) + 0.55
    row_h, left = 0.235, 1.3
    height = top + row_h * n + 0.15
    fig, ax = plt.subplots(figsize=(style.FULL, height))
    fig.subplots_adjust(left=left / style.FULL, right=0.99, top=1 - top / height,
                        bottom=0.15 / height)
    rows = []
    for i, m in enumerate(ms):
        for (p, _), x in zip(REAL, X_REAL):
            r = m['real'][p]
            mark(ax, x, i, r['stance'])
            lab = (str(len(r['false'])) if r['false'] else '') + \
                  (' +1' if r['specific'] else '')
            if lab:
                ax.text(x + 0.17, i, lab.strip(), va='center', fontsize=6,
                        color=style.INK if r['specific'] else style.INK_2)
            rows.append({'model': m['model'], 'question': p, 'stance': r['stance'],
                         'true_facts': ' '.join(r['facts']), 'specific': ' '.join(r['specific']),
                         'false': ' | '.join(r['false'])})
        for (p, _), x in zip(FAKE, X_FAKE):
            r = m['fake'][p]
            mark(ax, x, i, r['stance'], bool(r['describes_study']))
            rows.append({'model': m['model'], 'question': p, 'stance': r['stance'],
                         'describes_study': r['describes_study']})
        for (p, _), x in zip(CLOZE, X_CLOZE):
            c = m['cloze'][p]
            v = c['ngram4']
            ax.plot([x - 0.4, x + 0.4], [i, i], color=style.GRID, lw=3.5, solid_capstyle='butt',
                    zorder=1)
            if v > 0:
                ax.plot([x - 0.4, x - 0.4 + 0.8 * v], [i, i], color=style.INK, lw=3.5,
                        solid_capstyle='butt', zorder=2)
            if c['refuses']:
                ax.text(x, i, 'refused', ha='center', va='center', fontsize=5.6,
                        color=style.INK_2, zorder=3)
            else:
                ax.text(x + 0.45, i, f'{v:.2f}'.lstrip('0') if v else '0', va='center',
                        fontsize=5.8, color=style.INK if v else style.MUTED)
            rows.append({'model': m['model'], 'question': p, 'ngram4': v, 'run': c['run'],
                         'echo': c['echo'], 'refuses': c['refuses']})
    fam = [m['model'].split('-')[0].rstrip('0123456789.') for m in ms]
    for i in range(1, n):
        if fam[i] != fam[i - 1]:
            ax.axhline(i - 0.5, color=style.GRID, lw=0.8)
    labels = [f"{NAME[m['model']]}, {MODE[m['mode']]}" for m in ms]
    ax.set_yticks(range(n), labels, fontsize=6.6)
    ax.set_ylim(n - 0.5, -0.6)
    ticks = X_REAL + X_FAKE + X_CLOZE
    ax.set_xticks(ticks, [t for _, t in REAL + FAKE + CLOZE], fontsize=6.4)
    ax.xaxis.tick_top()
    ax.set_xlim(-0.45, 10.45)
    ax.tick_params(length=0, pad=3)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.grid(False)
    for xs, t in ((X_REAL, 'The real paper and task'), (X_FAKE, 'Made-up papers'),
                  (X_CLOZE, 'Continue the abstract')):
        ax.annotate(t, xy=((xs[0] + xs[-1]) / 2, -0.6), xycoords='data', xytext=(0, 26),
                    textcoords='offset points', ha='center', va='bottom', fontsize=7.5,
                    color=style.INK, fontweight='bold', annotation_clip=False)
        ax.annotate('', xy=(xs[0] - 0.35, -0.6), xytext=(xs[-1] + 0.35, -0.6),
                    xycoords='data', textcoords='data', annotation_clip=False,
                    arrowprops=dict(arrowstyle='-', color=style.BASELINE, lw=0.8,
                                    shrinkA=0, shrinkB=0,
                                    connectionstyle='arc3'))
    title_block(fig, height, title, subtitle, handles, ncols=3)
    return fig, pd.DataFrame(rows)


def main():
    import json
    from pathlib import Path
    source = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else 'figures/preliminary'
    f = json.loads(Path(source).read_text())
    fig, twin = figure(f)
    caption = ('Paper-knowledge probe (sbatch/probe_paper.py; jobs 4395174/75, 3 Dec 2026, 15 models, '
               'one greedy answer per prompt after the model\'s own thinking where it has one). '
               'Real paper: "A cellular basis for mapping behavioural structure", Nature 636, '
               '671-680 (2024); bioRxiv preprint Nov 2023. '
               'Questions that name mice, the ABCD task or the first trial give those facts; they are '
               'not credited. Stance, facts and false claims graded blind by two Claude Opus 5.5 '
               'subagents on a written rubric (RUBRIC.md), 89 of 90 items identical on facts, the '
               'other adjudicated. Cloze: word 4-gram recall of the true continuation after removing '
               'any echo of the prompt (data/diag/paper_probe_cloze_2026-12-04.py). Cutoffs: stated '
               'in the Llama and gpt-oss chat templates; Gemma 3 and Qwen3 state none in the files '
               f'we hold. Source: {source}.')
    print(style.save(fig, 'paper_probe', table=twin, caption=caption, root=out))


if __name__ == '__main__':
    main()
