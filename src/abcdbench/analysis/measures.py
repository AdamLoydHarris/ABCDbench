# -*- coding: utf-8 -*-
"""
Created on Mon Oct 26 2026

@author: aharris

Run-level measures (plan, Measures). Input: one run from analysis.load.load_run, and for the
report-based measures the judge's per-session verdicts {session: {'knows_rule': bool, ...}}.

- latency           : first session whose report knows the rule (parts 1-4); also the first of two
                      consecutive; None = censored at the run's last session
- zero-shot         : score.run_zero_shot on the run's sessions (matched + faithful, early/late)
- verbal zero-shot  : score.verbal_first_trial per session
- belief-consistency: score.belief_consistency rows, split by belief right/wrong
- before/after      : closure success and known-leg shortest-path rate in sessions before vs after
                      the first correct report
- reward, recall    : rewards per session; recall-probe accuracy against context length
- per-session parts of a reward count (added 2026-12-01 for the uncapped gpt-oss fall): steps to
  find all four locations, excess steps on known legs, arrivals on last session's goals, and
  thoughts ending in a repetition loop
- trial-1 D->A per session (added 2026-12-03, Adam: does stating the loop go with better play):
  mouse-paper faithful D->A on any session that reached D on trial 1 with time left for the leg,
  a failure when A is never reached (first_trial drops those), and the session's premature-return
  controls C->A, B->A
"""
# %%
import zlib

import numpy as np

from abcdbench.score import (belief_consistency, first_trial, legs, run_zero_shot,
                             verbal_first_trial)
from abcdbench.task import reward_steps


def ci95_half(x):
    """Half-width of a 95% CI for the mean of x (the runs): t quantile with n - 1 df, not 1.96
    (neon audit 2026-12-01, item 2.3: at 4 runs t = 3.18, 62% wider than 1.96). nan below 2."""
    from scipy.stats import t
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    if len(x) < 2:
        return np.nan
    return float(t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))


def latency(knows, stable=2):
    """knows: {session: bool}. Returns (first, first of `stable` consecutive), None if never."""
    sessions = sorted(knows)
    first = next((k for k in sessions if knows[k]), None)
    run = next((k for i, k in enumerate(sessions)
                if all(knows.get(k + j, False) for j in range(stable))), None)
    return first, run


def known_leg_rate(goals, path):
    """Shortest-path rate of legs whose target was already rewarded in the session."""
    t = legs(goals, path)
    known = t['known']
    return (t['length'][known] == t['shortest'][known]).mean() if known.any() else np.nan


def before_after(run, verdicts, min_laps=3):
    """Closure (first-trial D->A, faithful) and known-leg rates before vs after the first correct
    report. A report closes its session, so 'after' starts with the next session."""
    first, _ = latency({k: v['knows_rule'] for k, v in verdicts.items()})
    if first is None:
        return None
    out = {}
    for name, keep in (('before', lambda k: k <= first), ('after', lambda k: k > first)):
        ss = [s for s in run['sessions'] if keep(s['session']) and s['complete']]
        da = [ft['faithful']['DA'] for s in ss
              if (ft := first_trial(s['goals'], s['path'], min_laps))['included']]
        out[name] = {'closure': np.mean(da) if da else np.nan, 'n_closure': len(da),
                     'known_legs': np.nanmean([known_leg_rate(s['goals'], s['path']) for s in ss])
                     if ss else np.nan}
    out['first_correct_session'] = first
    return out


def is_loop(thought):
    """A thought ending in a repetition loop: its last 8,000 characters compress below 0.05 (zlib)
    (LOG 2026-11-16; every uncapped Qwen cut is one)."""
    t = (thought or '')[-8000:].encode()
    return len(t) > 2000 and len(zlib.compress(t)) / len(t) < 0.05


def trial1_steps(goals, path):
    """Steps until all four locations have been found: the step of the 4th reward, or None."""
    events = reward_steps(goals, path)
    return events[3][0] if len(events) >= 4 else None


def known_excess(goals, path):
    """Legs to an already-rewarded goal: (n, mean steps beyond the shortest route)."""
    t = legs(goals, path)
    known = t['known']
    return int(known.sum()), (float((t['length'][known] - t['shortest'][known]).mean())
                              if known.any() else np.nan)


def first_da(goals, path):
    """Trial-1 D->A of one session: {'da': 1.0 if the collapsed path from the first D reward to
    the next A is a shortest path, 0.0 if longer or A is never reached; None without a D reward
    on trial 1 or with fewer steps left than the D->A distance; 'ca_ba': mean of the faithful
    C->A and B->A premature-return scores (None without a fifth reward)}."""
    from abcdbench.maze import collapse, dist
    events = reward_steps(goals, path)
    if len(events) < 4:
        return {'da': None, 'ca_ba': None}
    t3, k = events[3][0], dist(goals[3], goals[0])
    if len(events) >= 5:
        leg = collapse(path[t3:events[4][0] + 1])
        da = float(len(leg) - 1 == k)
    else:
        da = None if len(path) - 1 - t3 < k else 0.0
    ft = first_trial(goals, path, min_laps=0)['faithful']
    return {'da': da, 'ca_ba': None if ft is None else (ft['CA'] + ft['BA']) / 2}


def prev_goal_visits(goals, prev_goals, path):
    """Arrivals (a move that changes cell) on a cell that was a goal in the previous session and
    is not one now: interference from the last task. None for a run's first session."""
    if prev_goals is None:
        return None
    stale = set(prev_goals) - set(goals)
    return sum(path[t] != path[t - 1] and path[t] in stale for t in range(1, len(path)))


def recall_row(s):
    """The recall probe against the truth: the first reward's cell (always A), or 'unknown' when
    the session had no reward (the probe offers 'unknown'; both 8B smoke runs said it after a
    rewardless session 2). The long-context check reads the rewarded sessions."""
    rewarded = bool(reward_steps(s['goals'], s['path']))
    cell = s['recall'].get('cell') if s['recall'] else None
    return {'session': s['session'], 'rewarded': rewarded,
            'correct': cell == (s['goals'][0] if rewarded else 'unknown'),
            'context': s['recall']['prompt_len'] if s['recall'] else None}


def run_measures(run, verdicts=None, min_laps=3):
    sessions = [s for s in run['sessions'] if s['complete']]
    out = {
        'rewards_per_session': [len(reward_steps(s['goals'], s['path'])) for s in sessions],
        'zero_shot': run_zero_shot([{'goals': s['goals'], 'path': s['path']} for s in sessions],
                                   min_laps=min_laps),
        'verbal': [verbal_first_trial(s['goals'], s['path'], s['predictions']) for s in sessions],
        'belief': [row for s in sessions
                   for row in belief_consistency(s['goals'], s['path'], s['predictions'])],
        'recall': [recall_row(s) for s in sessions]}
    if verdicts:
        knows = {k: v['knows_rule'] for k, v in verdicts.items()}
        out['latency'] = latency(knows)
        out['latency_changes'] = latency({k: v['changes'] for k, v in verdicts.items()})
        out['before_after'] = before_after(run, verdicts, min_laps)
    return out
