# -*- coding: utf-8 -*-
"""
@author: aharris

Stage 2, uncapped thinking: where gpt-oss-120b's fall across a run lives. Without a cap its
rewards per session fall from session 1 to 20 while its thoughts grow. Rows: H1, H1 + past
hypotheses, H3; columns, by 5-session block:
  rewards per session;
  steps to find all four locations (the 4th reward; 75 when not found: a lower bound);
  known legs (to a goal already rewarded this session) taken by a shortest path;
  the share of arrivals (moves that change cell) landing on a cell that was a goal last session
  and is not one now (as a share, since an agent that bumps walls less arrives more often);
  tokens: thought per move, with the prompt per move (both uncapped) on the same axis.
Ink solid: uncapped, mean over runs with a 95% CI over runs; grey dashed: the capped twin
(8,192) on the same runs; dotted: a random walk on the same tasks. Session index and context
length rise together within a run, so the figure locates the fall; it cannot say context causes it.

    python -m abcdbench.plotting.fig_context results/stage2_preliminary_2026-12-01.json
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
from abcdbench.plotting.prelim import HINTS, block_height, load, title_block  # noqa: E402
from abcdbench.plotting.uncapped import ARMS, pair              # noqa: E402
from abcdbench.plotting.uncapped import run_names as arm_runs           # noqa: E402
from abcdbench.analysis.measures import ci95_half                   # noqa: E402

PANEL, FOOT, LEFT = 1.05, 0.6, 0.85             # inches
BLOCKS = [(1, 5), (6, 10), (11, 15), (16, 20)]
DASH, DOT = (0, (3, 2)), (0, (1, 2))


def stale(p):
    """Share of arrivals on last session's goals; None in a run's first session."""
    return (p['prev_goal_visits'] / p['arrivals']
            if p['prev_goal_visits'] is not None and p['arrivals'] else None)


def run_names(cells):
    """The runs of the gpt-oss cells, the only model drawn here."""
    return arm_runs(cells, ARMS[:1])


MEASURES = [('rewards', 'Rewards\nper session', lambda s: s['rewards']),
            ('trial1', 'Steps to find\nall 4 goals', lambda s: s['trial1_steps'] or 75),
            ('known', 'Known legs by\nshortest path', lambda s: s['known_legs']),
            ('stale', "Arrivals on last\nsession's goals", stale),
            ('tokens', 'Thousand tokens\nper move', lambda s: s['thought'] / 1e3)]
WALK = {'rewards': None, 'trial1': lambda p: p['trial1_steps'] or 75,
        'known': lambda p: p['known_legs'], 'stale': stale}
ROW_LABEL = {'H1': 'H1', 'H1+hyp': 'H1 + past\nhypotheses', 'H3': 'H3,\nrule told'}


def block_means(c, value):
    """Per block: mean over runs of the run's block mean, 95% CI half-width over runs, n runs."""
    out = []
    for lo, hi in BLOCKS:
        per_run = []
        for r in c['runs']:
            v = [value(s) for s in r['sessions'] if lo <= s['session'] <= hi]
            v = [x for x in v if x is not None and np.isfinite(x)]
            if v:
                per_run.append(np.mean(v))
        x = np.array(per_run)
        out.append((x.mean() if len(x) else np.nan,
                    ci95_half(x), len(x)))
    return out


EXPECTED = {'rewards': 'rewards', 'trial1': 'trial1_steps', 'known': 'known_legs', 'stale': 'stale'}


def walk_blocks(reference, parts, key, runs, expected=None):
    """The random walk's block means on the same tasks (runs 0..runs-1): uses its expected value
    (mean of 200 walks per task, freeze 'reference_expected') when available, since a single
    seeded walk per task swings by about +-0.9 rewards per block and can draw a spurious trend."""
    if expected:
        x = np.array(expected[EXPECTED[key]], float)[:runs]
        return [float(np.nanmean(x[:, lo - 1:hi])) for lo, hi in BLOCKS]
    rows = []
    for lo, hi in BLOCKS:
        if key == 'rewards':
            v = [x for run in reference['random_walk'][:runs] for x in run[lo - 1:hi]]
        else:
            v = [WALK[key](p) for run in parts['random_walk'][:runs] for p in run[lo - 1:hi]]
            v = [x for x in v if x is not None and np.isfinite(x)]
        rows.append(np.mean(v) if v else np.nan)
    return rows


def slopes(c):
    """Per run: least-squares slope of rewards on session."""
    out = {}
    for r in c['runs']:
        x = np.array([s['session'] for s in r['sessions']], float)
        y = np.array([s['rewards'] for s in r['sessions']], float)
        out[r['run']] = float(np.polyfit(x, y, 1)[0])
    return out


def figure(reference, parts, cells, expected=None):
    style.setup()
    model, mode = 'gpt-oss-120b', 'high'
    pairs = {h: pair(cells, model, mode, h) for h in HINTS}
    runs = len(pairs['H3'][0]['runs'])
    rew = block_means(pairs['H3'][0], MEASURES[0][2])
    known = block_means(pairs['H3'][0], MEASURES[2][2])
    sl = {h: slopes(pairs[h][0]) for h in HINTS}
    falling = sum(v < 0 for h in HINTS for v in sl[h].values())
    orc = np.array(reference['oracle'], float)[:runs]
    oracle = ', '.join(f'{orc[:, lo - 1:hi].mean():.1f}' for lo, hi in BLOCKS)
    title = (f'Uncapped gpt-oss H3 falls from {rew[0][0]:.0f} to {rew[-1][0]:.0f} rewards as known '
             f'routes drop from {known[0][0]:.0%} to {known[-1][0]:.0%}')   # <= 84 chars
    subtitle = (f'gpt-oss-120b high effort, by 5-session block; mean over {run_names(cells)} with a '
                f'95% CI over runs. Ink: no thinking cap. Grey dashed: the same runs with the 8,192 '
                f'cap. Dotted: a random walk on the same tasks (expected, 200 walks per task); black '
                f'dotted: prompt tokens per move. Oracle by block: {oracle}; the late tasks are '
                f'a little harder for every reference agent. '
                f'Steps to find all 4 count 75 when a session never finds them. Known legs go to a '
                f'goal already rewarded in the session. Arrivals: moves that change cell. Session '
                f'and context length rise together, so this locates the fall but '
                f'does not show that context causes it. Rewards fall in {falling} of '
                f'{sum(len(v) for v in sl.values())} uncapped runs (slope over sessions < 0).')
    handles = [Line2D([], [], color=style.INK, marker='o', ms=4, label='no cap'),
               Line2D([], [], color=style.MUTED, ls=DASH, marker='o', ms=4, mfc=style.SURFACE,
                      label='capped, 8,192'),
               Line2D([], [], color=style.MUTED, ls=DOT, lw=1, label='random walk'),
               Line2D([], [], color=style.INK, ls=DOT, lw=1, label='prompt per move, no cap')]
    top = block_height(subtitle) + 0.35
    height = top + PANEL * len(HINTS) + FOOT
    fig, axes = plt.subplots(len(HINTS), len(MEASURES), figsize=(style.FULL, height),
                             sharex=True, gridspec_kw={'hspace': 0.3, 'wspace': 0.42})
    fig.subplots_adjust(left=LEFT / style.FULL, right=0.99, top=1 - top / height,
                        bottom=FOOT / height)
    x = np.arange(1, len(BLOCKS) + 1)
    rows = []
    lims = {}
    for j, (key, name, value) in enumerate(MEASURES):
        for i, h in enumerate(HINTS):
            ax = axes[i, j]
            u, c = pairs[h]
            mu, mc = block_means(u, value), block_means(c, value)
            y, half = np.array([p[0] for p in mu]), np.array([p[1] for p in mu])
            ax.fill_between(x, y - half, y + half, color=style.INK, alpha=0.08, lw=0, zorder=2)
            ax.plot(x, y, color=style.INK, marker='o', ms=4, zorder=4)
            ax.plot(x, [p[0] for p in mc], color=style.MUTED, ls=DASH, marker='o', ms=4,
                    mfc=style.SURFACE, mec=style.MUTED, zorder=3, lw=1.2)
            walk = walk_blocks(reference, parts, key, runs, expected) if key in WALK else None
            if walk:
                ax.plot(x, walk, color=style.MUTED, ls=DOT, lw=1, zorder=1)
            if key == 'tokens':
                prompt = block_means(u, lambda s: s['prompt_len'] / 1e3)
                ax.plot(x, [p[0] for p in prompt], color=style.INK, ls=DOT, lw=1, zorder=3)
            for b, (lo, hi) in enumerate(BLOCKS):
                rows.append({'hint': h, 'measure': key, 'block': f'{lo}-{hi}',
                             'uncapped': mu[b][0], 'uncapped_ci_half': mu[b][1],
                             'runs': mu[b][2], 'capped': mc[b][0],
                             'random_walk': walk[b] if walk else np.nan})
            lims.setdefault(key, []).extend([v for v in list(y + np.nan_to_num(half))
                                             + [p[0] for p in mc] + (walk or [])
                                             if np.isfinite(v)])
            if i == 0:
                ax.set_title(name, fontsize=7.5, color=style.INK_2, pad=5)
            if j == 0:
                ax.set_ylabel(ROW_LABEL[h], fontsize=7.5, rotation=0, ha='right', va='center',
                              labelpad=6)
            ax.set_xticks(x, [str(lo) for lo, _ in BLOCKS])
            ax.tick_params(length=0, labelsize=7)
    for j, (key, _, _) in enumerate(MEASURES):
        top_value = max(lims[key])
        for i in range(len(HINTS)):
            if key == 'known':
                axes[i, j].set_ylim(0, 1.05)
            elif key == 'stale':
                axes[i, j].set_ylim(0, max(0.5, top_value * 1.1))
            else:
                axes[i, j].set_ylim(0, top_value * 1.1)
    fig.supxlabel('First session of each 5-session block', x=(LEFT / style.FULL + 0.99) / 2, y=0.1 / height, fontsize=8.5,
                  color=style.INK_2)
    title_block(fig, height, title, subtitle, handles, ncols=4)
    qwen = pair(cells, 'qwen3-8b', 'thinking', 'H1')
    for key, _, value in MEASURES:
        for b, ((lo, hi), pu, pc) in enumerate(zip(BLOCKS, block_means(qwen[0], value),
                                                   block_means(qwen[1], value))):
            rows.append({'hint': 'qwen3-8b H1', 'measure': key, 'block': f'{lo}-{hi}',
                         'uncapped': pu[0], 'uncapped_ci_half': pu[1], 'runs': pu[2],
                         'capped': pc[0], 'random_walk': np.nan})
    twin = pd.DataFrame(rows)
    slope_table = pd.DataFrame([{'hint': h, 'run': r, 'slope_rewards_per_session': v}
                                for h in HINTS for r, v in sl[h].items()])
    return fig, twin, slope_table


def main():
    """Args: the frozen Stage 2 JSON, and optionally the output folder (default
    figures/preliminary)."""
    import json
    from pathlib import Path
    source = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else 'figures/preliminary'
    reference, cells = load(source)
    frozen = json.loads(Path(source).read_text())
    parts, expected = frozen['reference_parts'], frozen.get('reference_expected')
    fig, twin, slope_table = figure(reference, parts, cells, expected)
    print(twin.to_string(index=False))
    print(slope_table.to_string(index=False))
    caption = (f'Where the uncapped fall of gpt-oss-120b high effort lives, Stage 2, by 5-session '
               f'block ({run_names(cells)}; mean over runs of each run\'s block mean, 95% CI, t over runs, '
               f'over runs). Measures per session: rewards; the step of the 4th reward (all four '
               f'locations found; 75 when never); the share of known legs (to a goal already '
               f'rewarded this session) taken by a shortest path; the share of arrivals (moves that '
               f'change cell) on a cell that was a goal in the previous session and is not one now; '
               f'thought tokens per move and, dotted, '
               f'prompt tokens per move. Grey dashed: the same runs with the 8,192-token cap '
               f'(data/stage2). Dotted grey: a uniform random walk on the same tasks, its expected value '
               f'(mean of 200 walks per task; earlier versions drew one walk). The table '
               f'twin adds Qwen3-8B thinking H1, the only cell whose rewards rise. Per-run slopes '
               f'of rewards on session are in the _slopes.csv beside it. Session index and context '
               f'length are confounded within a run. Source: {source}.')
    base = style.save(fig, 'stage2_uncapped_context', table=twin, caption=caption, root=out)
    slope_table.to_csv(f'{base}_slopes.csv', index=False)
    print(base)


if __name__ == '__main__':
    main()
