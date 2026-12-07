"""Audit 2026-12-01, item 1.1: Stage 1 told-loop score = mean over COMPLETED legs (stage1.score),
so a trial stuck after one shortest leg scores 1.0. Rescore = shortest legs / 9 planned legs
(1 + 4 laps x 2). Per cell: as reported, rescored, incomplete trials. Reads the raw records
(last record per key wins, as stage1 does for v2 over v1 is NOT replicated here: v1 and v2 shown
by root).

    PYTHONPATH=src python data/diag/told_loop_rescore_2026-12-03.py
"""
import glob
import json
from collections import defaultdict

import numpy as np

from abcdbench.spatial import read_records

PLANNED = 9
rows = []
for root in ('data/spatial', 'data/spatial_v2', 'data/spatial_v3_restate'):
    for path in sorted(glob.glob(f'{root}/*__told.jsonl')):
        recs = {}
        for r in read_records(path):
            if 'legs_shortest' in r:
                recs[json.dumps(r.get('key'))] = r
        if not recs:
            continue
        legs = [r['legs_shortest'] for r in recs.values()]
        old = np.mean([np.mean(x) if x else 0.0 for x in legs])
        new = np.mean([sum(x) / PLANNED for x in legs])
        rows.append((root.split('/')[-1], path.split('/')[-1].removesuffix('__told.jsonl'), len(legs),
                     sum(len(x) < PLANNED for x in legs), old, new))
rows.sort(key=lambda x: x[4] - x[5], reverse=True)
print(f'{len(rows)} told-loop cells; inflated by > 0.05: {sum(o - n > 0.05 for *_, o, n in rows)}')
print('\n| root | cell | trials | incomplete | reported | rescored (/9) | inflation |\n|---|---|---|---|---|---|---|')
for r in rows[:12]:
    print(f'| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]:.3f} | {r[5]:.3f} | {r[4] - r[5]:+.3f} |')
print('\nrowcol cells that pass the closed gate (the ones the pages quote):')
for r in rows:
    if '__rowcol' in r[1] and (r[1].startswith('gpt-oss') or r[1].startswith('qwen3-8b')):
        print(f'| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]:.3f} | {r[5]:.3f} | {r[4] - r[5]:+.3f} |')
