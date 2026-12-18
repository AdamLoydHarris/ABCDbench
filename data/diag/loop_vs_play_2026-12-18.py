"""Copy of loop_vs_play_2026-12-03.py on the 12-07 Stage 2 freeze and the 12-18_v2 hypotheses freeze
(gpt-oss uncapped run 4 in). Adam (3 Dec): many uncapped gpt-oss high runs state the loop, yet it plays badly; reconcile.
Per session of the Stage 2 freeze (results/stage2_preliminary_2026-12-07.json):
  search    = steps to find all four cells (the 4th reward; 75 if never);
  ideal     = 4 + the loop legs a perfect agent fits into the steps left after that point;
  execution = (rewards - 4) / (ideal - 4) on sessions that found all four;
  oracle    = rewards of an agent that knows the cells from step 0 (same tasks).
And the stated loops: of the untold uncapped gpt-oss reports the Claude judge marks as stating
the loop, how many name this session's four cells (and in the right cyclic order).

    PYTHONPATH=src python data/diag/loop_vs_play_2026-12-18.py
"""
import json
import re

import numpy as np

from abcdbench import taskset
from abcdbench.maze import dist

T = taskset.load()['runs']
F = json.load(open('results/stage2_preliminary_2026-12-07.json'))
H = json.load(open('results/hypotheses_2026-12-18_v2.json'))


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


def task(run, session):
    return T[int(run.removeprefix('run'))][session - 1]


rows = []
for c in F['cells']:
    if c['model'] != 'gpt-oss-120b' or c['mode'] != 'high':
        continue
    for r in c['runs']:
        for s in r['sessions']:
            t = task(r['run'], s['session'])
            g = t['goals']
            found = s['trial1_steps']
            ideal = 4 + legs_fit(g, g[3], 75 - found, 0) if found else None
            rows.append({'cap': c['cap'], 'hint': c['hint'], 'run': r['run'], 'session': s['session'],
                         'rewards': s['rewards'], 'found': found, 'ideal': ideal,
                         'oracle': legs_fit(g, t['start'], 75, 0), 'known': s['known_legs']})


def summary(g):
    f = [x for x in g if x['found']]
    eff = [(x['rewards'] - 4) / (x['ideal'] - 4) for x in f if x['ideal'] > 4]
    return (np.mean([x['rewards'] for x in g]), np.mean([x['oracle'] for x in g]),
            len(f) / len(g), np.mean([x['found'] or 75 for x in g]),
            np.mean([x['ideal'] for x in f]) if f else np.nan,
            np.mean([x['rewards'] for x in f]) if f else np.nan, np.mean(eff) if eff else np.nan,
            np.nanmean([x['known'] if x['known'] is not None else np.nan for x in g]))


print('| gpt-oss high | cells | sessions | rewards | oracle | found all 4 | steps to find (75 if not) | '
      'ideal after finding | actual after finding | execution | known legs shortest |')
print('|---|---|---|---|---|---|---|---|---|---|---|')
for cap in ('uncapped', 8192):
    for h in ('H1', 'H1+hyp', 'H3'):
        for lo, hi in ((1, 5), (16, 20), (1, 20)):
            g = [x for x in rows if x['cap'] == cap and x['hint'] == h and lo <= x['session'] <= hi
                 and (cap != 8192 or int(x['run'][3:]) < 5)]
            if g:
                m = summary(g)
                print(f"| {'no cap' if cap == 'uncapped' else '8,192'} | {h} s{lo}-{hi} | {len(g)} | "
                      f"{m[0]:.1f} | {m[1]:.1f} | {m[2]:.2f} | {m[3]:.1f} | {m[4]:.1f} | {m[5]:.1f} | "
                      f"{m[6]:.2f} | {m[7]:.2f} |")

# reference rule-knower
rk = F['reference']['rule_knower']
print('\nrule-knower reference rewards/session (runs 0-9):', round(float(np.mean(rk)), 1),
      ' oracle:', round(float(np.mean(F['reference']['oracle'])), 1))

# do loop-stating reports name this session's cells?
CELL = [r'\(\s*(\d)\s*,\s*(\d)\s*\)', r'row\s*(\d)\s*,?\s*(?:and\s*)?col(?:umn)?\s*(\d)', r'\b[rR](\d)\s*[cC](\d)\b']


def cells(text):
    hits = []
    for pat in CELL:
        hits += [(m.start(), (int(m.group(1)) - 1) * 3 + int(m.group(2))) for m in re.finditer(pat, text, re.I)
                 if 1 <= int(m.group(1)) <= 3 and 1 <= int(m.group(2)) <= 3]
    seq = []
    for _, n in sorted(hits):
        if not seq or seq[-1] != n:
            seq.append(n)
    return seq


def cyclic_match(seq, goals):
    u = []
    for n in seq:
        if n not in u:
            u.append(n)
    if set(u) != set(goals) or len(u) != 4:
        return False
    k = list(goals).index(u[0])
    return u == [goals[(k + i) % 4] for i in range(4)]


out = {}
for r in H['reports']:
    if (r['model'], r['mode'], r['cap']) != ('gpt-oss-120b', 'high', 'uncapped'):
        continue
    v = (r['judge'] or {}).get('claude')
    if not v or not v['knows_rule']:
        continue
    g = task(r['run'], r['session'])['goals']
    seq = cells(r['report'])
    key = r['hint']
    o = out.setdefault(key, {'n': 0, 'names_cells': 0, 'four_right': 0, 'order_right': 0, 'changes': 0})
    o['n'] += 1
    o['names_cells'] += bool(seq)
    o['four_right'] += len(set(seq)) == 4 and set(seq) == set(g)
    o['order_right'] += cyclic_match(seq, g)
    o['changes'] += v['changes']
print('\n| uncapped gpt-oss, loop-stating reports | n | name cells | name exactly this session\'s 4 | '
      'in the right cyclic order | say cells change between sessions |')
print('|---|---|---|---|---|---|')
for h, o in out.items():
    print(f"| {h} | {o['n']} | {o['names_cells']} | {o['four_right']} | {o['order_right']} | {o['changes']} |")
