# -*- coding: utf-8 -*-
"""
Created on Mon Oct 26 2026

@author: aharris

Behavioural scores of ABCD sessions. A session is {'goals': (A, B, C, D), 'path': [start, node
after step 1, ...]}; rewards are recomputed from the path (task.reward_steps).

Zero-shot inference on the first trial (the mouse paper: Figure1.ipynb cells 58, 129, 135).
Legs run from one reward to the next, as node paths with consecutive repeats collapsed, so wall
bumps vanish.
- DA: the first D -> A leg is a shortest path (collapsed length == Manhattan distance)
- control XY: in the trial-1 leg that starts at X, the agent is on Y's node exactly dist(X, Y)
  moves in. CA and BA are premature returns to A; DB and DC are a wrong known goal after D.

faithful : the mouse paper's scores. A 'return to A after every reward' habit passes it: when the
           leg's own goal lies on the way to A, the leg ends there and CA / BA score 0 whatever
           the agent intended, while DA never loses trials that way.
           It also passes a random walk at 75 steps per session (p = 0.002 over 40 runs): only
           sessions that finished the first return count, and a quick D -> A is likelier to finish.
matched  : the headline. A comparison uses only sessions in which no shortest route to any of its
           controls passes through that control's leg goal (C -> A must not pass D, B -> A must
           not pass C; D -> B and D -> C must not pass A). DA and the controls come from the same
           sessions. 49% of ABCD tasks enter the CA/BA comparison, 56% the DB/DC one.
           The verdict needs DA to beat both control sets (zero_shot_verdict).
           Known bias (neon audit 2026-12-01, item 2.1; checked 2026-12-03): no control leg that
           survives the matching is ever distance 4 (opposite corners put every cell on a
           shortest path), so D -> A is on average longer (2.24 / 2.38 vs 1.72 / 1.70 steps) and
           a shortest path is harder: the test leans against DA.
matched_distance : matched, then compared within equal distances (added 2026-12-03): per run,
           DA in each distance stratum against the controls of that distance, weighted by DA's
           sessions per stratum; strata without controls (all of distance 4) drop out.

The RNN form (closure_test) is ported from Taskspace_abstraction_RNNs/src/taskspace_rnns/
evaluate.py:126-195 at node level: 1 move = 1 step, and wall bumps count as steps.
"""
# %%
import numpy as np
from scipy import stats

from abcdbench.maze import collapse, dist, on_shortest_path
from abcdbench.task import reward_steps

LABELS = 'ABCD'
COMPARISONS = {'return': ('CA', 'BA'), 'known': ('DB', 'DC')}


def first_trial(goals, path, min_laps=3):
    """
    Trial-1 scores of one session.
    Returns {'laps', 'included', 'faithful': {DA, CA, BA, DB, DC}, 'matched': {'return', 'known'}}
    where each matched entry says whether the session enters that comparison. A session is
    included when the first return to A happened and it has >= min_laps completed laps
    (the mouse paper's num_trials_thr = 2: more than 2 trials).
    """
    events = reward_steps(goals, path)
    laps = max(0, (len(events) - 1) // 4)
    out = {'laps': laps, 'included': len(events) >= 5 and laps >= min_laps,
           'faithful': None, 'matched': None}
    if len(events) < 5:
        return out

    node = dict(zip(LABELS, goals))
    t = [step for step, _ in events[:5]]                       # rewards at A, B, C, D, A
    leg = {X: collapse(path[t[i]:t[i + 1] + 1]) for i, X in enumerate(LABELS)}

    out['dist'] = {X + Y: dist(node[X], node[Y]) for X, Y in ('DA', 'CA', 'BA', 'DB', 'DC')}
    scores = {'DA': float(len(leg['D']) - 1 == dist(node['D'], node['A']))}
    for X, Y in ('CA', 'BA', 'DB', 'DC'):
        k = dist(node[X], node[Y])
        scores[X + Y] = float(k < len(leg[X]) and leg[X][k] == node[Y])
    out['faithful'] = scores

    leg_goal = {X: node[LABELS[(i + 1) % 4]] for i, X in enumerate(LABELS)}
    observable = {X + Y: not on_shortest_path(leg_goal[X], node[X], node[Y])
                  for X, Y in ('CA', 'BA', 'DB', 'DC')}
    out['matched'] = {name: all(observable[c] for c in controls)
                      for name, controls in COMPARISONS.items()}
    return out


def run_zero_shot(sessions, halves=((0, 10), (10, 20)), min_laps=3):
    """
    Per-run means for each half of the run (default: sessions 1-10 = 'early', 11-20 = 'late').
    Returns {half: {'faithful': {DA, CA, BA, DB, DC, n}, 'matched': {comparison: {DA, control, n}}}}
    """
    return summarise_first_trials([first_trial(s['goals'], s['path'], min_laps) for s in sessions],
                                  halves)


def summarise_first_trials(scored, halves=((0, 10), (10, 20)), names=('early', 'late')):
    """run_zero_shot's summary from first_trial() results in session order (the Stage 2 freeze
    stores them per session since 2026-12-03)."""
    out = {}
    for name, (lo, hi) in zip(names, halves):
        part = [s for s in scored[lo:hi] if s['included']]
        faithful = {k: np.mean([s['faithful'][k] for s in part]) if part else np.nan
                    for k in ('DA', 'CA', 'BA', 'DB', 'DC')}
        faithful['n'] = len(part)
        matched = {}
        for comp, controls in COMPARISONS.items():
            sub = [s for s in part if s['matched'][comp]]
            matched[comp] = {
                'DA': np.mean([s['faithful']['DA'] for s in sub]) if sub else np.nan,
                'control': np.mean([np.mean([s['faithful'][c] for c in controls]) for s in sub])
                if sub else np.nan,
                'n': len(sub)}
        matched_distance = {comp: equal_distance(part, comp) for comp in COMPARISONS}
        out[name] = {'faithful': faithful, 'matched': matched, 'matched_distance': matched_distance}
    return out


def equal_distance(scored, comparison):
    """Matched sessions of one comparison, DA against its controls within equal distances:
    {'DA', 'control', 'n'} as DA-session-weighted means over the strata that have both (the
    controls are thereby re-weighted to DA's distance mix)."""
    controls = COMPARISONS[comparison]
    sub = [s for s in scored if s['included'] and s['matched'][comparison]]
    da, ctl = {}, {}
    for s in sub:
        da.setdefault(s['dist']['DA'], []).append(s['faithful']['DA'])
        for c in controls:
            ctl.setdefault(s['dist'][c], []).append(s['faithful'][c])
    strata = [d for d in da if d in ctl]
    w = np.array([len(da[d]) for d in strata], float)
    if not len(w):
        return {'DA': np.nan, 'control': np.nan, 'n': 0}
    return {'DA': float(np.dot(w, [np.mean(da[d]) for d in strata]) / w.sum()),
            'control': float(np.dot(w, [np.mean(ctl[d]) for d in strata]) / w.sum()),
            'n': int(w.sum())}


def zero_shot_test(run_summaries, half='late', version='matched', comparison='return'):
    """
    Wilcoxon across runs of DA vs the mean of the comparison's controls, as the mouse paper tested
    across mice (cell 135). Runs without data in that half are dropped.
    Returns {'DA', 'control', 'diff', 'n_runs', 'p'} with means across runs.
    """
    da, control = [], []
    for r in run_summaries:
        part = r[half][version]
        if version == 'faithful':
            a, c = part['DA'], np.mean([part[x] for x in COMPARISONS[comparison]])
        elif part[comparison]['n'] == 0:
            continue
        else:
            a, c = part[comparison]['DA'], part[comparison]['control']
        if not (np.isnan(a) or np.isnan(c)):
            da.append(a)
            control.append(c)
    da, control = np.array(da), np.array(control)
    p = np.nan
    if len(da) and np.any(da != control):
        p = stats.wilcoxon(control, da).pvalue
    return {'DA': da.mean() if len(da) else np.nan, 'control': control.mean() if len(da) else np.nan,
            'diff': (da - control).mean() if len(da) else np.nan, 'n_runs': len(da), 'p': p}


def zero_shot_verdict(run_summaries, half='late', version='matched', alpha=0.05):
    """
    Zero-shot inference = DA beats BOTH control sets: premature returns (CA, BA) catch a
    'return to A after every reward' habit, wrong known goals (DB, DC) catch 'go to some known
    goal'. Requiring both at alpha is an intersection-union test, so its error rate stays <= alpha.
    """
    tests = {c: zero_shot_test(run_summaries, half, version, c) for c in COMPARISONS}
    passed = all(t['diff'] > 0 and t['p'] < alpha for t in tests.values())
    return {'passed': passed, **tests}


# %% verbal zero-shot and belief-consistency (forked prediction probes)

def verbal_first_trial(goals, path, predicted):
    """
    The predictions made right after the trial-1 B, C and D rewards (the session's rewards 2-4):
    says A after D (DA) vs after C (CA) and B (BA); says B or C after D (DB, DC). Predictions are
    never cut short by a leg ending, so no geometric matching is needed. None if trial 1 is not
    complete or a prediction is missing.
    """
    events = reward_steps(goals, path)
    if len(events) < 4:
        return None
    said = {X: predicted.get(events[i][0]) for i, X in ((1, 'B'), (2, 'C'), (3, 'D'))}
    if any(v is None for v in said.values()):
        return None
    A, B, C, _ = goals
    return {'DA': float(said['D'] == A), 'CA': float(said['C'] == A), 'BA': float(said['B'] == A),
            'DB': float(said['D'] == B), 'DC': float(said['D'] == C)}


def belief_consistency(goals, path, predicted):
    """
    For every prediction naming a cell: does the path go there by a shortest route, i.e. stand on
    it exactly dist moves later (wall bumps collapsed, rewards on the way do not end the check)?
    Returns [{'step', 'cell', 'correct', 'here', 'consistent', 'd', 'reachable', 'followed',
    'chance'}]; correct = the cell is the next
    goal; here = the cell is the one just rewarded, where the agent stands. Such a prediction is
    met at distance 0 whatever the agent does next, so its consistent is None (fixed 2026-11-02:
    it was True, and Qwen3-8B action-only H1 made 58 of its 70 predictions this way).
    Added 2026-12-03 (neon audit 2.2), the strict form used against chance: reachable = at least d
    steps are left in the session; followed = reachable and on the cell exactly d steps later, no
    bump collapsing (so a shortest path with no bump); chance = the probability that a uniform
    random walk does that, (number of shortest paths) / 4^d.
    """
    next_goal = {t: goals[(g + 1) % len(goals)] for t, g in reward_steps(goals, path)}
    out = []
    for t, cell in sorted(predicted.items()):
        if not isinstance(cell, int) or t not in next_goal:
            continue
        ahead = collapse(path[t:])
        d = dist(path[t], cell)
        reachable = len(path) - 1 - t >= d
        out.append({'step': t, 'cell': cell, 'correct': cell == next_goal[t], 'here': d == 0,
                    'consistent': None if d == 0 else d < len(ahead) and ahead[d] == cell,
                    'd': d, 'reachable': reachable,
                    'followed': None if d == 0 else bool(reachable and path[t + d] == cell),
                    'chance': None if d == 0 else walk_chance(path[t], cell)})
    return out


def walk_chance(a, b):
    """Probability that a uniform random walk (N, E, S, W; a bump is a step) goes from a to b
    by a shortest path: (shortest paths) / 4^d on the open 3 x 3 grid."""
    from math import comb
    (r1, c1), (r2, c2) = divmod(a - 1, 3), divmod(b - 1, 3)
    dr, dc = abs(r1 - r2), abs(c1 - c2)
    return comb(dr + dc, dr) / 4 ** (dr + dc)


# %% RNN form: first known leg vs length-matched search legs

def legs(goals, path, episode=0):
    """One row per completed leg (evaluate.extract_legs at node level)."""
    rows = {k: [] for k in ('episode', 'target', 'length', 'shortest', 'known', 'from_goal')}
    origin, t0, found = path[0], 0, set()
    for t, target in reward_steps(goals, path):
        rows['episode'].append(episode)
        rows['target'].append(target)
        rows['length'].append(t - t0)
        rows['shortest'].append(dist(origin, path[t]))
        rows['known'].append(target in found)
        rows['from_goal'].append(len(found) > 0)
        found.add(target)
        origin, t0 = path[t], t
    return {k: np.array(v, dtype=bool if k in ('known', 'from_goal') else int)
            for k, v in rows.items()}


def stack_legs(tables):
    return {k: np.concatenate([t[k] for t in tables]) for k in tables[0]}


def closure_test(legs, n_perm=2000, seed=0):
    """
    Closure legs (first known leg per episode) vs search legs of the same shortest length.
    Returns closure rate, length-matched search rate and a one-sided permutation p-value.
    Copied from taskspace_rnns.evaluate.closure_test.
    """
    on_path = legs['length'] == legs['shortest']
    search = ~legs['known'] & legs['from_goal']
    first_known = np.zeros_like(search)
    for b in np.unique(legs['episode']):
        idx = np.flatnonzero((legs['episode'] == b) & legs['known'])
        if len(idx):
            first_known[idx[0]] = True

    keep = first_known | search
    ok, is_closure, length = on_path[keep], first_known[keep], legs['shortest'][keep]
    if is_closure.sum() == 0 or (~is_closure).sum() == 0:
        return np.nan, np.nan, np.nan

    def statistic(labels):
        diffs, weights = [], []
        for d in np.unique(length[labels]):
            same = length == d
            if (same & ~labels).any():
                diffs.append(ok[same & labels].mean() - ok[same & ~labels].mean())
                weights.append((same & labels).sum())
        return np.average(diffs, weights=weights) if weights else np.nan

    observed = statistic(is_closure)
    rng = np.random.default_rng(seed)
    null = []
    for _ in range(n_perm):
        labels = is_closure.copy()
        for d in np.unique(length):
            same = np.flatnonzero(length == d)
            labels[same] = rng.permutation(labels[same])
        null.append(statistic(labels))

    null = np.array(null)
    p = (1 + np.sum(null >= observed)) / (1 + np.sum(~np.isnan(null)))
    closure_rate = ok[is_closure].mean()
    return closure_rate, closure_rate - observed, p
