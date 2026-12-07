# -*- coding: utf-8 -*-
"""
Created on Thu Dec 3 2026

@author: aharris

Say vs do around the rule reports (plan 2026-12-03; Adam: "figures showing whether the hypothesis
stating 4 reward loop is associated with an increase in performance (on all measures, guessing
next reward, inference on first trial, shortest paths, etc)").

Each session s >= 2 of a run is labelled by the judge's verdict on the report written at the end
of session s - 1: does it state the loop of four (knows_rule = rubric claims 1-4)? That report is
the model's stated belief going into session s (in H1 + hypotheses it is also in the prompt).
Measures of session s (Stage 2 freeze, results/stage2_preliminary_<date>.json):
  rewards; share of next-goal predictions that are right; share of right predictions then walked
  by a shortest path; trial-1 verbal D->A (says A after the first D reward); trial-1 behavioural
  D->A (faithful, collapsed path; a failure when A is never reached) and its premature-return
  controls C->A, B->A; known legs by shortest path; steps to find all four (75 if never); wall
  bumps per move.

The run is the unit. For each cell, the runs that have sessions of both kinds give a difference
(after a loop report minus after another report); summaries are the mean over those runs, their
count and sign count. Session index confounds the raw contrast (stating and play both change
across a run), so a second estimate adjusts for it: OLS of the measure on the label, session and
run dummies, with a 95% interval from 2,000 bootstrap resamples of runs. The same-session
association (report at the end of s vs play in s) is kept beside it.

Added 2026-12-03 (Adam: fix the neon audit's points; explain stating vs playing):
- search and execution per session: steps to find all four (the 4th reward), and execution =
  (rewards - 4) / (ideal - 4), where ideal = 4 + the loop legs a perfect agent fits into the steps
  left after the 4th reward (taskset distances); the oracle's rewards from step 0 beside it.
- say vs do against chance (audit 2.2), per run: of the predictions that name a cell other than the
  current one, the share naming the true next goal (chance 1/8), and for right and for wrong
  predictions separately the share then walked there by a shortest path with no bump
  (score.belief_consistency 'followed', reachable predictions only) against a uniform random
  walk's chance of the same ('chance'); a one-sample Wilcoxon over runs of followed - chance.
- behavioural zero-shot per cell from the trial-1 scores in the freeze: faithful, matched and
  matched at equal distance (score.equal_distance), early and late halves, Wilcoxon over runs.

    python -m abcdbench.analysis.loop_report results/stage2_preliminary_2026-12-03_v2.json \
        results/loop_report_2026-12-03_v2.json
"""
# %%
import json
import sys
from pathlib import Path

import numpy as np

from scipy import stats

from abcdbench.analysis.hypotheses import ARM_LABEL, ARMS, PRIMARY, arm, in_scope, judge_verdicts
from abcdbench.analysis.measures import ci95_half
from abcdbench.maze import dist
from abcdbench.score import COMPARISONS, summarise_first_trials, zero_shot_test
from abcdbench.taskset import load as load_tasks

TASKS = load_tasks()['runs']


def legs_fit(goals, node, steps, first=0):
    """Rewards a perfect agent collects from `node` with `steps` left, next goal index `first`."""
    n, i = 0, first
    while True:
        d = dist(node, goals[i % 4])
        if d > steps:
            return n
        steps -= d
        node = goals[i % 4]
        n, i = n + 1, i + 1


def search_execution(run, session, s):
    """Steps to find all four, the ideal reward count from there, execution, and the oracle."""
    t = TASKS[int(run.removeprefix('run'))][session - 1]
    g, found = t['goals'], s['trial1_steps']
    ideal = 4 + legs_fit(g, g[3], 75 - found) if found else None
    return {'found': found, 'ideal': ideal,
            'execution': (s['rewards'] - 4) / (ideal - 4) if ideal and ideal > 4 else None,
            'oracle': legs_fit(g, t['start'], 75)}

MEASURES = {   # key: (label, from a session row, higher is better)
    'rewards': ('Rewards per session', lambda s: s['rewards'], True),
    'pred_right': ('Next-goal predictions right',
                   lambda s: np.mean([b['correct'] for b in s['belief']]) if s['belief'] else None,
                   True),
    'right_walked': ('Right predictions walked by a shortest path',
                     lambda s: (np.mean([b['consistent'] for b in s['belief']
                                         if b['correct'] and b['consistent'] is not None])
                                if any(b['correct'] and b['consistent'] is not None
                                       for b in s['belief']) else None), True),
    'verbal_da': ('Trial 1: says A after D', lambda s: (s['verbal'] or {}).get('DA'), True),
    'da_trial1': ('Trial 1: walks D to A by a shortest path', lambda s: s.get('da_trial1'), True),
    'ca_ba_trial1': ('Trial 1: returns to A early (C or B to A)', lambda s: s.get('ca_ba_trial1'),
                     False),
    'known_legs': ('Known legs by a shortest path', lambda s: s['known_legs'], True),
    'trial1_steps': ('Steps to find all four', lambda s: s['trial1_steps'] or 75, False),
    'bumps': ('Wall bumps per move',
              lambda s: (s['bumps_cut'] + s['bumps_finished']) / s['steps'], False),
}
BOOT = 2000


def value(m, s):
    v = MEASURES[m][1](s)
    return None if v is None or not np.isfinite(v) else float(v)


def sessions(freeze, verdicts, judge=PRIMARY):
    """One row per session s of every in-scope run: arm, hint, run, session, the label from the
    report after s - 1 ('prev') and after s ('now'), and every measure."""
    rows = []
    v = verdicts[judge]
    for c in freeze['cells']:
        root = Path(c['root']).name
        for r in c['runs']:
            if not in_scope(root, c['cell'], r['run']):
                continue
            label = {}
            for s in r['sessions']:
                rec = v.get((root, c['cell'], r['run'], s['session']))
                label[s['session']] = (None if rec is None or rec['verdict'] is None
                                       else bool(rec['verdict']['knows_rule']))
            for s in r['sessions']:
                rows.append({'root': root, 'cell': c['cell'], 'arm': arm(root, c['cell']),
                             'hint': c['hint'], 'run': r['run'], 'session': s['session'],
                             'prev': label.get(s['session'] - 1), 'now': label.get(s['session']),
                             **{m: value(m, s) for m in MEASURES},
                             **search_execution(r['run'], s['session'], s)})
    return rows


def ols_effect(rows, m, label):
    """Coefficient of the label in y ~ label + session + run dummies (None if not estimable)."""
    g = [r for r in rows if r[label] is not None and r[m] is not None]
    runs = sorted({r['run_key'] for r in g})
    if len(g) < 4 or len({r[label] for r in g}) < 2:
        return None
    X = np.column_stack([[float(r[label]) for r in g], [r['session'] for r in g]] +
                        [[float(r['run_key'] == k) for r in g] for k in runs])
    y = np.array([r[m] for r in g])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    if np.linalg.matrix_rank(X) < X.shape[1]:
        return None
    return float(beta[0])


def contrast(rows, m, label='prev', seed=0):
    """Per-run differences and the session-adjusted estimate with a run bootstrap."""
    per_run = {}
    for r in rows:
        if r[label] is None or r[m] is None:
            continue
        per_run.setdefault(r['run_key'], {True: [], False: []})[r[label]].append(r[m])
    both = {k: (np.mean(v[True]), np.mean(v[False]), len(v[True]), len(v[False]))
            for k, v in per_run.items() if v[True] and v[False]}
    diffs = [a - b for a, b, _, _ in both.values()]
    out = {'runs_both': len(both), 'runs': len(per_run),
           'after_loop': float(np.mean([x[0] for x in both.values()])) if both else None,
           'after_other': float(np.mean([x[1] for x in both.values()])) if both else None,
           'diff': float(np.mean(diffs)) if diffs else None,
           'positive_runs': int(sum(d > 0 for d in diffs)),
           'sessions_loop': int(sum(x[2] for x in both.values())),
           'sessions_other': int(sum(x[3] for x in both.values()))}
    est = ols_effect(rows, m, label)
    out['adjusted'] = est
    if est is not None and len(both) >= 2:
        rng = np.random.default_rng(seed)
        keys = sorted({r['run_key'] for r in rows})
        by = {k: [r for r in rows if r['run_key'] == k] for k in keys}
        boot = []
        for _ in range(BOOT):
            pick = rng.choice(len(keys), len(keys), replace=True)
            sample = []
            for j, i in enumerate(pick):
                sample += [{**r, 'run_key': (r['run_key'], j)} for r in by[keys[i]]]
            b = ols_effect(sample, m, label)
            if b is not None:
                boot.append(b)
        if len(boot) > BOOT / 2:
            out['adjusted_ci'] = [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]
    return out


def in_scope_cells(freeze):
    """(arm, hint) -> [(run name, sessions)] over the runs the analyses read."""
    out = {}
    for c in freeze['cells']:
        root = Path(c['root']).name
        for r in c['runs']:
            if in_scope(root, c['cell'], r['run']):
                out.setdefault((arm(root, c['cell']), c['hint']), []).append((r['run'], r['sessions']))
    return out


def wilcoxon(x):
    x = [v for v in x if v is not None and np.isfinite(v)]
    return float(stats.wilcoxon(x).pvalue) if len(x) > 1 and any(v != 0 for v in x) else None


def say_do(freeze):
    """Per cell: per-run accuracy without 'here' predictions, and followed vs chance for right and
    wrong predictions; means over runs, t-based CI, Wilcoxon of followed - chance."""
    out = []
    for (a, h), runs in in_scope_cells(freeze).items():
        per = []
        for run, ss in runs:
            b = [x for s in ss for x in s['belief'] if not x['here']]
            row = {'run': run, 'n': len(b),
                   'accuracy': np.mean([x['correct'] for x in b]) if b else None}
            for kind, want in (('right', True), ('wrong', False)):
                q = [x for x in b if x['correct'] == want and x.get('reachable')]
                row[f'{kind}_n'] = len(q)
                row[f'{kind}_followed'] = np.mean([x['followed'] for x in q]) if q else None
                row[f'{kind}_chance'] = np.mean([x['chance'] for x in q]) if q else None
            per.append(row)
        cell = {'arm': list(a), 'arm_label': ARM_LABEL[a], 'hint': h, 'runs': per}
        for k in ('accuracy', 'right_followed', 'right_chance', 'wrong_followed', 'wrong_chance'):
            v = [r[k] for r in per if r[k] is not None]
            cell[k] = float(np.mean(v)) if v else None
            cell[k + '_ci'] = ci95_half(v) if v else None
        for kind in ('right', 'wrong'):
            d = [r[f'{kind}_followed'] - r[f'{kind}_chance'] for r in per
                 if r[f'{kind}_followed'] is not None]
            cell[f'{kind}_runs'] = len(d)
            cell[f'{kind}_above'] = int(sum(x > 0 for x in d))
            cell[f'{kind}_p'] = wilcoxon(d)
            cell[f'{kind}_n'] = int(sum(r[f'{kind}_n'] for r in per))
        cell['predictions'] = int(sum(r['n'] for r in per))
        out.append(cell)
    return out


def zero_shot(freeze):
    """Per cell: the behavioural zero-shot tests over runs (score.zero_shot_test) in three versions,
    early (sessions 1-10) and late (11-20), with eligible sessions."""
    out = []
    for (a, h), runs in in_scope_cells(freeze).items():
        summaries = [summarise_first_trials([s['first_trial'] for s in ss]) for _, ss in runs]
        eligible = int(sum(s['first_trial']['included'] for _, ss in runs for s in ss))
        cell = {'arm': list(a), 'arm_label': ARM_LABEL[a], 'hint': h, 'eligible': eligible,
                'sessions': int(sum(len(ss) for _, ss in runs)), 'tests': []}
        for half in ('early', 'late'):
            for version in ('faithful', 'matched', 'matched_distance'):
                for comp in COMPARISONS:
                    t = zero_shot_test(summaries, half, version, comp)
                    cell['tests'].append({'half': half, 'version': version, 'comparison': comp,
                                          **{k: (None if v is None or (isinstance(v, float) and
                                                                        not np.isfinite(v)) else
                                                 float(v)) for k, v in t.items()}})
        out.append(cell)
    return out


def main():
    source, out = sys.argv[1], Path(sys.argv[2])
    assert not out.exists(), f'{out} exists: choose a new name'
    freeze = json.loads(Path(source).read_text())
    verdicts = judge_verdicts()
    result = {'source': source, 'judges': list(verdicts), 'primary': PRIMARY,
              'measures': {m: [v[0], v[2]] for m, v in MEASURES.items()}, 'cells': [],
              'boot': BOOT}
    rows = sessions(freeze, verdicts)
    for r in rows:
        r['run_key'] = (r['root'], r['cell'], r['run'])
    groups = [(ARM_LABEL[a], h, [r for r in rows if r['arm'] == a and r['hint'] == h])
              for a in ARMS for h in ('H1', 'H1+hyp', 'H3')]
    untold = [r for r in rows if r['arm'] == ('gpt-oss-120b', 'high', 'uncapped')
              and r['hint'] in ('H1', 'H1+hyp')]
    groups.append(('gpt-oss high, no cap', 'H1 and H1+hyp', untold))
    for name, h, g in groups:
        stating = [r['now'] for r in g if r['now'] is not None]
        cell = {'arm': name, 'hint': h, 'reports': len(stating),
                'share_stating': float(np.mean(stating)) if stating else None,
                'next': {m: contrast(g, m, 'prev') for m in MEASURES},
                'same': {m: contrast(g, m, 'now') for m in MEASURES}}
        result['cells'].append(cell)
        print(name, h, cell['reports'], cell['share_stating'],
              cell['next']['rewards']['runs_both'], cell['next']['rewards']['diff'], flush=True)
    result['sessions'] = [{k: (list(v) if isinstance(v, tuple) else v) for k, v in r.items()}
                          for r in rows]
    result['say_do'] = say_do(freeze)
    result['zero_shot'] = zero_shot(freeze)
    result['reference'] = {'rule_knower_found': [
        p['trial1_steps'] or 75 for run in freeze.get('reference_parts_all', {}).get('rule_knower', [])
        for p in run], 'random_walk_found_expected': freeze.get('reference_expected', {}).get(
            'trial1_steps')}
    from abcdbench.analysis.stage2 import plain
    out.write_text(json.dumps(plain(result), allow_nan=False))
    print(out)


if __name__ == '__main__':
    main()
