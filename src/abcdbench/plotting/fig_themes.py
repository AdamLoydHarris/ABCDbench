# -*- coding: utf-8 -*-
"""
@author: aharris

Stage 2 rule reports: which arm states which theme. Left: a heatmap, rows the
themes, columns the 21 cells (7 arms x H1, H1 + past hypotheses, H3); a cell's value is the
mean over runs of the share of that run's 20 reports in the theme (blue sequential, labelled
where >= 10%). Right: what each theme claims, by the primary judge (Claude Opus 5.5): the share of
its reports passing each rubric claim, as dot area, with knows_rule (claims 1-4) last.

    python -m abcdbench.plotting.fig_themes results/hypotheses_2026-12-03.json
"""
# %%
import sys
import textwrap

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt                                     # noqa: E402
import numpy as np                                                   # noqa: E402
import pandas as pd                                                  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap                # noqa: E402

from abcdbench.plotting import style                                 # noqa: E402
from abcdbench.plotting.prelim import block_height, title_block      # noqa: E402
from abcdbench.plotting.themes import (ARM_SHORT, HINT_SHORT, load, share, theme_color,  # noqa: E402
                                       theme_name)

HINTS = ('H1', 'H1+hyp', 'H3')
CLAIMS = [('fixed_set', '1 fixed set'), ('fixed_order', '2 fixed order'), ('cycles', '3 cycles back'),
          ('four', '4 exactly four'), ('changes', '5 cells move'), ('no_hypothesis', 'no rule'),
          ('knows_rule', 'states the loop')]
ARM_TWO = {'Qwen action': 'Qwen\naction', 'Qwen CoT': 'Qwen\nCoT', 'Qwen think 16k': 'Qwen\nthink 16k',
           'Qwen think, no cap': 'Qwen think,\nno cap', 'gpt-oss low': 'gpt-oss\nlow',
           'gpt-oss high 8k': 'gpt-oss\nhigh 8k', 'gpt-oss high, no cap': 'gpt-oss high,\nno cap'}
ROW, LEFT = 0.3, 1.75
BLUES = LinearSegmentedColormap.from_list('blues', [style.SURFACE] + [style.BLUE[s] for s in
                                                                      (100, 250, 400, 550, 700)])


def figure(f, judge=None):
    style.setup()
    judge = judge or f.get('primary_judge')
    k, arms = f['k'], f['arms']
    M = np.array([[(share(f, a, h, '1-20', t) or {}).get('mean') or 0 for a in arms for h in HINTS]
                  for t in range(k)])
    has_judge = judge in (f.get('judges') or {})
    # told: the share in the loop themes (those whose reports the judge reads as the loop, >= 0.8;
    # on 3 Dec themes 1 and 2, Qwen's words and gpt-oss's); untold: each arm's most common theme
    # in H1
    loop = ([t for t, th in enumerate(f['themes']) if th['judge'][judge]['knows_rule'] >= 0.8]
            if has_judge else [0, 1])
    told_loop = M[loop][:, 2::3].sum(0)
    lead = {a: int(np.argmax(M[:, j * 3])) for j, a in enumerate(arms)}
    title = (f'Told, every arm states the loop ({told_loop.min():.0%}+) in its own words; '
             f'untold, {len(set(lead.values()))} leading ideas')
    subtitle = ('Left: share of each cell\'s rule reports in each theme, mean over runs of the '
                'run\'s share over sessions 1-20 (numbers where >= 10%). Columns: arm, then H1 '
                '(told a rule exists), H1 + hyp. (its own past reports in context) and H3 (told '
                'the rule).' + (' Right: share of the theme\'s reports the judge (Claude Opus 5.5) '
                                'passes on each rubric claim; area = share.'
                                if has_judge else ''))
    top = block_height(subtitle, legend=False) + 0.75
    heat_w = 0.205 * len(arms) * 3
    height = top + ROW * k + 0.35
    fig = plt.figure(figsize=(style.FULL, height))
    ax = fig.add_axes([LEFT / style.FULL, 0.35 / height, heat_w / style.FULL, ROW * k / height])
    ax.imshow(M, aspect='auto', cmap=BLUES, vmin=0, vmax=max(0.6, M.max()),
              interpolation='nearest')
    for t in range(k):
        for c in range(M.shape[1]):
            if M[t, c] >= 0.1:
                ax.text(c, t, f'{M[t, c]:.0%}'.replace('%', ''), ha='center', va='center',
                        fontsize=6, color=style.SURFACE if M[t, c] > 0.35 else style.INK)
    for j in range(1, len(arms)):
        ax.axvline(j * 3 - 0.5, color=style.SURFACE, lw=3)
    ax.set_xticks(range(M.shape[1]), [HINT_SHORT[h].replace(' + hyp.', '+') for _ in arms
                                      for h in HINTS], fontsize=5.8, rotation=0)
    ax.xaxis.tick_top()
    for j, a in enumerate(arms):
        ax.text(j * 3 + 1, -1.35, ARM_TWO[ARM_SHORT[a]], ha='center', va='bottom', fontsize=6.5,
                color=style.INK_2, linespacing=1.1)
    ax.set_yticks(range(k), [''] * k)
    for t in range(k):
        name = '\n'.join(textwrap.wrap(theme_name(f, t), 28)[:2])
        ax.text(-0.95, t, name, ha='right', va='center', fontsize=6.8, color=style.INK,
                linespacing=1.05)
        ax.add_patch(plt.Rectangle((-0.75, t - 0.32), 0.18, 0.64, color=theme_color(t, k),
                                   clip_on=False, transform=ax.transData))
    ax.tick_params(length=0)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    rows = [{'theme': t + 1, 'name': theme_name(f, t), 'arm': ARM_SHORT[a], 'hint': h,
             'share': (share(f, a, h, '1-20', t) or {}).get('mean'),
             'ci_half': (share(f, a, h, '1-20', t) or {}).get('ci_half'),
             'runs': (share(f, a, h, '1-20', t) or {}).get('runs')}
            for t in range(k) for a in arms for h in HINTS]
    if has_judge:
        x0 = (LEFT + heat_w + 0.15) / style.FULL
        bx = fig.add_axes([x0, 0.35 / height, 0.99 - x0, ROW * k / height])
        for c, (claim, label) in enumerate(CLAIMS):
            for t in range(k):
                v = f['themes'][t]['judge'][judge][claim]
                bx.scatter([c], [t], s=10 + 110 * v, color=style.INK if claim == 'knows_rule'
                           else style.INK_2, alpha=0.9, linewidths=0)
            bx.text(c, -0.75, label, ha='center', va='bottom', fontsize=6, color=style.INK_2,
                    rotation=90)
        bx.set_xlim(-0.6, len(CLAIMS) - 0.4)
        bx.set_ylim(k - 0.5, -0.5)
        bx.set_axis_off()
        for t in range(k):
            rows.append({'theme': t + 1, 'name': theme_name(f, t), 'arm': 'judge ' + judge,
                         **{c: f['themes'][t]['judge'][judge][c] for c, _ in CLAIMS}})
    title_block(fig, height, title, subtitle)
    return fig, pd.DataFrame(rows)


def main():
    """Args: the hypotheses freeze, and optionally the output folder (default
    figures/preliminary)."""
    source = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else 'figures/preliminary'
    f = load(source)
    fig, twin = figure(f)
    caption = ('Themes of the Stage 2 rule reports by cell. Heatmap: per cell (arm x hint), the '
               'mean over runs of each run\'s share of its sessions 1-20 reports in each theme '
               '(table twin: 95% CI half-widths and runs). Dots: per theme, the share of reports '
               'the primary judge (Claude Opus 5.5, judge.py rubric) passes on '
               'claims 1-5, no hypothesis and knows_rule (claims 1-4). Judge results are not yet '
               f'validated against hand labels (labels_v1 blank). Source: {source}.')
    print(style.save(fig, 'hypotheses_themes', table=twin, caption=caption, root=out))


if __name__ == '__main__':
    main()
