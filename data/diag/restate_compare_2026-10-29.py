"""RESTATE test (LOG 2026-10-29): row and column, step by step and deep, default prompts (v1 or
v2 folder) against the RESTATE variant (data/spatial_v3_restate). Per model-mode: rates with n,
the re-plan-from-start share of later steps, and the share of bare CoT replies. Read-only.

    . sbatch/env.sh; python data/diag/restate_compare_2026-10-29.py
"""
import os

from abcdbench.spatial import read_records

STEP = {'N': -3, 'S': 3, 'E': 1, 'W': -1}
CELLS = [('qwen3-8b', ['action', 'cot', 'thinking']), ('qwen3-14b', ['action', 'cot', 'thinking']),
         ('gpt-oss-120b', ['low', 'high']), ('gemma3-27b', ['action', 'cot'])]


def dist(a, b):
    (r1, c1), (r2, c2) = divmod(a - 1, 3), divmod(b - 1, 3)
    return abs(r1 - r2) + abs(c1 - c2)


def land(pos, a):
    if a is None or (a == 'E' and pos % 3 == 0) or (a == 'W' and pos % 3 == 1):
        return pos
    nxt = pos + STEP[a]
    return nxt if 1 <= nxt <= 9 else pos


def summary(records):
    """(successes, n, re-plan-from-start share of later steps, bare-reply share of steps)."""
    later = from_start = steps = bare = 0
    for r in records:
        start, goal = r['key'][4], r['key'][5]
        first = {m for m in STEP if dist(land(start, m), goal) < dist(start, goal)}
        for t, (pos, a, x) in enumerate(zip(r['path'], r['actions'], r['reads'])):
            steps += 1
            bare += x['n_reasoning'] <= 3
            if t and pos != start:
                later += 1
                from_start += dist(land(pos, a), goal) >= dist(pos, goal) and a in first
    return sum(r['success'] for r in records), len(records), from_start / max(later, 1), \
        bare / max(steps, 1)


def default(m, mode, form):
    for root in ('data/spatial_v2', 'data/spatial'):
        path = f'{root}/{m}__{mode}__rowcol__{form}.jsonl'
        if os.path.exists(path):
            return read_records(path)


print('| model-mode | form | default rate | RESTATE rate | re-plans from start, default → RESTATE | '
      'bare CoT replies, default → RESTATE |')
print('|---|---|---|---|---|---|')
for m, modes in CELLS:
    for mode in modes:
        for form in ('closed', 'deep'):
            path = f'data/spatial_v3_restate/{m}__{mode}__rowcol__{form}.jsonl'
            if not os.path.exists(path):
                continue
            k0, n0, f0, b0 = summary(default(m, mode, form))
            k1, n1, f1, b1 = summary(read_records(path))
            bare = f'{b0:.3f} → {b1:.3f}' if mode == 'cot' else ''
            print(f"| {m} {mode} | {'step by step' if form == 'closed' else 'deep'} | "
                  f"{k0}/{n0} = {k0 / n0:.3f} | {k1}/{n1} = {k1 / n1:.3f} | {f0:.3f} → {f1:.3f} | "
                  f"{bare} |")
