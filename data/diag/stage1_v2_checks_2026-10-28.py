"""Checks behind LOG 2026-10-28 13:12, on data/spatial_v2. Read-only.
1. Qwen3 CoT, closed loop: bare replies (<= 3 tokens), their move quality, invented log lines.
2. Cued action-only routes: what reading the first line changes (analysis.stage1.first_line).
3. Llama CoT, closed loop: steps cut at the cap, and how many repeat one line 4+ times.

    . sbatch/env.sh; python data/diag/stage1_v2_checks_2026-10-28.py
"""
import glob
import json
from collections import Counter, defaultdict

from abcdbench.analysis.stage1 import first_line
from abcdbench.spatial import read_records

ROOT = 'data/spatial_v2'
FORMATS = ['grid', 'rowcol', 'numbered', 'natural']
STEP = {'N': -3, 'S': 3, 'E': 1, 'W': -1}


def dist(a, b):
    (r1, c1), (r2, c2) = divmod(a - 1, 3), divmod(b - 1, 3)
    return abs(r1 - r2) + abs(c1 - c2)


def good(pos, action, goal):
    """The move takes the agent one step closer to the goal (no wall bump)."""
    if action is None or (action == 'E' and pos % 3 == 0) or (action == 'W' and pos % 3 == 1):
        return False
    nxt = pos + STEP[action]
    return 1 <= nxt <= 9 and dist(nxt, goal) < dist(pos, goal)


print('| model | CoT steps | bare replies | good moves, bare | good moves, reasoned | invented log lines |')
print('|---|---|---|---|---|---|')
for m in ['qwen3-8b', 'qwen3-14b', 'qwen3-32b']:
    c = Counter()
    for fmt in FORMATS:
        for r in read_records(f'{ROOT}/{m}__cot__{fmt}__closed.jsonl'):
            for pos, a, x in zip(r['path'], r['actions'], r['reads']):
                kind = 'bare' if x['n_reasoning'] <= 3 else 'reasoned'
                c['n'] += 1
                c[kind] += 1
                c[kind + '_good'] += good(pos, a, r['key'][5])
                c['log'] += 'reward +' in x['text']
    print(f"| {m} | {c['n']} | {c['bare']} | {c['bare_good'] / max(c['bare'], 1):.3f} | "
          f"{c['reasoned_good'] / max(c['reasoned'], 1):.3f} | {c['log']} |")

print('\n| model | cued routes | first line read where the runner read none | of which shortest | '
      'first line differs from the runner |')
print('|---|---|---|---|---|')
by_model = defaultdict(list)
for path in sorted(glob.glob(f'{ROOT}/*__action__*__open.jsonl')):
    by_model[path.split('/')[-1].split('__')[0]] += read_records(path)
for m, records in by_model.items():
    read = first_line(records)
    new = sum(r['moves'] is None and x['moves'] is not None for r, x in zip(records, read))
    win = sum(r['moves'] is None and x['success'] for r, x in zip(records, read))
    diff = sum(r['moves'] is not None and x['moves'] != r['moves'] for r, x in zip(records, read))
    print(f'| {m} | {len(records)} | {new} | {win} | {diff} |')

print('\n| model | CoT closed-loop steps | cut at the cap | cut and one line repeated 4+ times |')
print('|---|---|---|---|')
for m in ['llama3.2-1b', 'llama3.2-3b', 'llama3.1-8b']:
    n = cut = loop = 0
    for fmt in FORMATS:
        for r in read_records(f'{ROOT}/{m}__cot__{fmt}__closed.jsonl'):
            for x in r['reads']:
                n += 1
                if x['truncated']:
                    cut += 1
                    lines = Counter(ln.strip() for ln in x['text'].splitlines() if ln.strip())
                    loop += bool(lines) and lines.most_common(1)[0][1] >= 4
    print(f'| {m} | {n} | {cut} = {cut / n:.3f} | {loop} = {loop / max(cut, 1):.3f} of cut |')
