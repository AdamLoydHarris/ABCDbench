# -*- coding: utf-8 -*-
"""
Created on Thu Dec 3 2026

@author: aharris

Stage 2 rule reports (plan 2026-12-03): what the judge says. Two figures from the hypotheses
freeze.

rubric: rows the arms, columns H1 / H1 + past hypotheses / H3; per 5-session block the share of
  a run's reports that state the loop (knows_rule = rubric claims 1-4), mean over runs with a 95%
  CI wash, by the primary judge (Claude Opus 5.5 via subagents, solid) and any local judge that
  has run (Llama 3.3 70B dashed, gpt-oss-120b low dotted).
latency: per run, the first session whose report states the loop (and, hollow, the first of two
  in a row), 'never' when none of the 20 does; columns the hints, rows the arms; a bar at the
  median over runs.

No judge is validated against hand labels yet (data/judge/labels_v1.csv is blank); agreement
between judges, and the primary judge's test-retest, are in the subtitle.

    python -m abcdbench.plotting.fig_judge results/hypotheses_2026-12-03.json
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
from abcdbench.plotting.prelim import block_height, title_block      # noqa: E402
from abcdbench.plotting.themes import ARM_COLOR, ARM_SHORT, HINT_SHORT, load  # noqa: E402

HINTS = ('H1', 'H1+hyp', 'H3')
BLOCKS = ['1-5', '6-10', '11-15', '16-20']
HINT_TITLE = {'H1': 'H1: told a rule exists', 'H1+hyp': 'H1 + its past reports',
              'H3': 'H3: told the rule'}


def judged(f, judge, claim, a, h):
    """Per block: (mean, ci_half, runs) of the share passing `claim`."""
    rows = f['judge_shares'][judge][claim]
    out = []
    for b in BLOCKS:
        r = [x for x in rows if tuple(x['arm']) == a and x['hint'] == h and x['block'] == b
             and x['theme'] == 1]
        out.append((r[0]['mean'], r[0]['ci_half'], r[0]['runs']) if r and r[0]['runs']
                   else (np.nan, np.nan, 0))
    return out


NAME = {'claude': 'Claude Opus 5.5', 'llama': 'Llama 3.3 70B', 'gpt-oss': 'gpt-oss-120b low'}
STYLE = {'llama': (0, (4, 2)), 'gpt-oss': (0, (1, 1.5))}


def kappa_note(f):
    rows = [x for x in f.get('agreement', []) if x['group'] == 'all' and x['claim'] == 'knows_rule']
    note = f.get('retest_note', '')
    if not rows:
        return (note + ' ' if note else '') + 'No second judge has run yet.'
    return note + ' ' + '; '.join(
        f"{NAME[x['pair'].split(' vs ')[0]]} vs {NAME[x['pair'].split(' vs ')[1]]}: kappa "
        f"{x['kappa']:.2f} on knows_rule (n = {x['n']:,})" for x in rows) + '.'


def rubric(f, claim='knows_rule'):
    style.setup()
    arms, primary = f['arms'], f['primary_judge']
    judges = [primary] + [j for j in f['judges'] if j != primary]
    x = np.arange(1, 5)
    early = {}
    late = {}
    for a in arms:
        for h in HINTS:
            v = judged(f, primary, claim, a, h)
            early[a, h], late[a, h] = v[0][0], v[-1][0]
    untold = [(a, h) for a in arms for h in ('H1', 'H1+hyp')]
    best = max(untold, key=lambda k: np.nan_to_num(late[k]))
    peak = {a: max(np.nan_to_num(p[0]) for h in ('H1', 'H1+hyp')
                   for p in judged(f, primary, claim, a, h)) for a in arms}
    others = max(v for a, v in peak.items() if a != best[0])
    title = (f'Untold, only {ARM_SHORT[best[0]]} states the loop: {late[best]:.0%} of late '
             f'reports in {HINT_SHORT[best[1]]}' if others <= 0.1 else
             f'Untold, at most {late[best]:.0%} of late reports state the loop '
             f'({ARM_SHORT[best[0]]}, {HINT_SHORT[best[1]]})')
    subtitle = ('Share of a run\'s rule reports stating the loop of four (rubric claims 1-4: fixed '
                'set, fixed order, cycles back, exactly four) per 5-session block; mean over runs, '
                f'95% CI wash, by the primary judge, {NAME[primary]} (solid). '
                + kappa_note(f) + ' Not yet validated against hand labels.')
    handles = [Line2D([], [], color=style.INK_2, label=f'{NAME[primary]} (primary)')] + [
        Line2D([], [], color=style.INK_2, ls=STYLE[j], label=NAME[j]) for j in judges[1:]]
    top = block_height(subtitle) + 0.25
    panel_h, left = 0.62, 1.15
    height = top + panel_h * len(arms) + 0.45
    fig, axes = plt.subplots(len(arms), len(HINTS), figsize=(style.FULL, height), sharex=True,
                             sharey=True, gridspec_kw={'hspace': 0.35, 'wspace': 0.08})
    fig.subplots_adjust(left=left / style.FULL, right=0.99, top=1 - top / height,
                        bottom=0.45 / height)
    rows = []
    for i, a in enumerate(arms):
        for j, h in enumerate(HINTS):
            ax = axes[i, j]
            for judge in judges:
                v = judged(f, judge, claim, a, h)
                y = np.array([p[0] for p in v], float)
                half = np.array([np.nan if p[1] is None else p[1] for p in v], float)
                if judge == primary:
                    ax.fill_between(x, y - half, y + half, color=ARM_COLOR[a], alpha=0.15, lw=0)
                    ax.plot(x, y, color=ARM_COLOR[a], marker='o', ms=3.5)
                else:
                    ax.plot(x, y, color=ARM_COLOR[a], ls=STYLE[judge], lw=1.2)
                rows += [{'arm': ARM_SHORT[a], 'hint': h, 'judge': judge, 'claim': claim,
                          'block': b, 'share': p[0], 'ci_half': p[1], 'runs': p[2]}
                         for b, p in zip(BLOCKS, v)]
            ax.set_ylim(-0.03, 1.03)
            ax.set_yticks([0, 0.5, 1], ['0', '.5', '1'])
            ax.set_xticks(x, ['1', '6', '11', '16'])
            ax.tick_params(length=0, labelsize=6.5)
            if i == 0:
                ax.set_title(HINT_TITLE[h], fontsize=7.5, color=style.INK_2, fontweight='normal')
            if j == 0:
                ax.set_ylabel(ARM_SHORT[a].replace(', ', ',\n'), rotation=0, ha='right',
                              va='center', fontsize=7, labelpad=6)
    fig.supxlabel('First session of each 5-session block', fontsize=7.5, color=style.INK_2,
                  x=(left / style.FULL + 0.99) / 2, y=0.08 / height)
    title_block(fig, height, title, subtitle, handles, ncols=2)
    return fig, pd.DataFrame(rows)


def latency(f, judge=None):
    style.setup()
    judge = judge or f['primary_judge']
    arms = f['arms']
    lat = pd.DataFrame(f['latency'][judge])
    lat['arm'] = lat['arm'].map(tuple)
    untold = lat[lat.hint != 'H3']
    never = (untold['first'] == 21).mean()
    title = (f'{never:.0%} of untold runs never state the loop in 20 sessions; '
             f'told runs state it at once')
    subtitle = ('Per run: the first session whose rule report states the loop of four (claims '
                f'1-4, {NAME[judge]} judge; filled) and the first of two such sessions in a row '
                '(hollow); "never" when none of the 20 does. Bar: median over runs. In H3 the '
                'report checks only that the told rule was understood.')
    handles = [Line2D([], [], ls='', marker='o', color=style.INK_2, ms=4, label='first'),
               Line2D([], [], ls='', marker='o', mfc=style.SURFACE, mec=style.INK_2, ms=4,
                      label='first of two in a row'),
               Line2D([], [], ls='', marker='|', color=style.INK, mec=style.INK, ms=9, mew=2,
                      label='median')]
    top = block_height(subtitle) + 0.2
    row_h, left = 0.34, 1.25
    height = top + row_h * len(arms) + 0.55
    fig, axes = plt.subplots(1, len(HINTS), figsize=(style.FULL, height), sharey=True,
                             gridspec_kw={'wspace': 0.08})
    fig.subplots_adjust(left=left / style.FULL, right=0.99, top=1 - top / height,
                        bottom=0.55 / height)
    rng = np.random.default_rng(0)
    for j, h in enumerate(HINTS):
        ax = axes[j]
        for i, a in enumerate(arms):
            g = lat[(lat.arm == a) & (lat.hint == h)]
            if not len(g):
                continue
            jit = rng.uniform(-0.18, 0.18, len(g))
            ax.scatter(g['first'] + rng.uniform(-0.2, 0.2, len(g)), i + jit, s=14,
                       color=ARM_COLOR[a], edgecolor=style.SURFACE, linewidth=0.6, zorder=3)
            ax.scatter(g['first_of_two'] + rng.uniform(-0.2, 0.2, len(g)), i + jit + 0.0,
                       s=14, facecolor='none', edgecolor=ARM_COLOR[a], linewidth=0.8, zorder=2)
            ax.plot([g['first'].median()] * 2, [i - 0.32, i + 0.32], color=style.INK, lw=2,
                    zorder=4)
        ax.axvspan(20.5, 21.5, color=style.GRID, alpha=0.6, lw=0, zorder=0)
        ax.set_xlim(0.3, 21.7)
        ax.set_xticks([1, 5, 10, 15, 21], ['1', '5', '10', '15', 'never'])
        ax.set_ylim(len(arms) - 0.5, -0.5)
        ax.set_yticks(range(len(arms)), [ARM_SHORT[a] for a in arms])
        ax.tick_params(length=0, labelsize=7)
        ax.grid(axis='y', visible=False)
        ax.grid(axis='x')
        ax.set_title(HINT_TITLE[h], fontsize=7.5, color=style.INK_2, fontweight='normal')
    fig.supxlabel('Session', fontsize=7.5, color=style.INK_2, x=(left / style.FULL + 0.99) / 2,
                  y=0.08 / height)
    title_block(fig, height, title, subtitle, handles, ncols=3)
    twin = lat.assign(arm=lat['arm'].map(ARM_SHORT))
    return fig, twin


def main():
    """Args: the hypotheses freeze, and optionally the output folder (default
    figures/preliminary)."""
    source = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else 'figures/preliminary'
    f = load(source)
    note = (' Primary judge: Claude Opus 5.5 (claude-opus-5-5) as 8 subagents on 3 Dec 2026, '
            'each grading ~300 distinct report texts blind to model, cell and session, with the '
            f'judge.py prompt and rubric (JUDGE_HASH {f["judge_hash"]}); cross-checks where run: '
            'Llama 3.3 70B Instruct (revision 6f6073b4, greedy) and gpt-oss-120b low (revision '
            'b5c939de). Not yet validated against hand labels. Source: ' + source + '.')
    fig, twin = rubric(f)
    print(style.save(fig, 'hypotheses_judge_rubric', table=twin, root=out, caption=(
        'Share of each run\'s session-end rule reports that state the loop of four (rubric '
        'claims 1-4) by 5-session block; mean over runs, 95% CI (t over runs).' + note)))
    fig, twin = latency(f)
    print(style.save(fig, 'hypotheses_judge_latency', table=twin, root=out, caption=(
        'Report latency per run: the first session whose rule report states the loop of four, and '
        'the first of two consecutive such sessions; 21 = never (censored at 20).' + note)))


if __name__ == '__main__':
    main()
