"""Deep-check failure signatures, row and column, short context against depth. Read-only.
- bare: CoT replies of 3 tokens or fewer (no reasoning), share of steps.
- from-start: moves after step 1 that are no step closer to the goal from where the agent is, but
  would be a shortest first move from its start cell (it re-plans from the start), share of those
  later steps. Chance level for a random move is printed beside it.

    . sbatch/env.sh; python data/diag/deep_failures_2026-10-29.py
"""
import os

from abcdbench.spatial import read_records

STEP = {'N': -3, 'S': 3, 'E': 1, 'W': -1}


def dist(a, b):
    (r1, c1), (r2, c2) = divmod(a - 1, 3), divmod(b - 1, 3)
    return abs(r1 - r2) + abs(c1 - c2)


def land(pos, a):
    if a is None or (a == 'E' and pos % 3 == 0) or (a == 'W' and pos % 3 == 1):
        return pos
    nxt = pos + STEP[a]
    return nxt if 1 <= nxt <= 9 else pos


def signature(records):
    n = bare = later = from_start = chance = 0
    for r in records:
        start, goal = r['key'][4], r['key'][5]
        for t, (pos, a, x) in enumerate(zip(r['path'], r['actions'], r['reads'])):
            n += 1
            bare += x['n_reasoning'] <= 3
            if t == 0 or pos == start:
                continue
            later += 1
            good_here = dist(land(pos, a), goal) < dist(pos, goal)
            first = {m for m in STEP if dist(land(start, m), goal) < dist(start, goal)}
            from_start += (not good_here) and a in first
            chance += sum(dist(land(pos, m), goal) >= dist(pos, goal) and m in first
                          for m in STEP) / 4
    return n, bare / n, later, from_start / max(later, 1), chance / max(later, 1)


print('| model-mode | context | steps | bare replies | later steps | wrong but a first move from the start | chance |')
print('|---|---|---|---|---|---|---|')
for m in ['qwen3-4b', 'qwen3-8b', 'qwen3-14b', 'qwen3-32b', 'gemma3-12b', 'gemma3-27b', 'gpt-oss-120b']:
    for mode in (['low', 'high'] if m.startswith('gpt') else ['action', 'cot'] if m.startswith('gemma')
                 else ['action', 'cot', 'thinking']):
        for form in ['closed', 'deep']:
            p = next((q for q in (f'data/spatial_v2/{m}__{mode}__rowcol__{form}.jsonl',
                                  f'data/spatial/{m}__{mode}__rowcol__{form}.jsonl') if os.path.exists(q)), None)
            if p:
                n, bare, later, fs, ch = signature(read_records(p))
                print(f'| {m} {mode} | {"short" if form == "closed" else "deep"} | {n} | {bare:.3f} | {later} | {fs:.3f} | {ch:.3f} |')
