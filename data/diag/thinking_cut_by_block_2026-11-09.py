"""Where thinking is cut, by session block (LOG 2026-11-09): the case for an uncapped run.

Moves and probes of every Stage 2 thinking cell: gpt-oss-120b high at 8,192 (runs 0-4, the runs
read in every cell), gpt-oss-120b low (same cap, never reached), and Qwen3-8B thinking at 16,384
(data/stage2_cap16k). Per cell and block of sessions (1-5, 6-10, 11-15, 16-20): thought length,
the share cut (`truncated`: the thought did not close itself), and the share whose budget the
window shrank (`window_clip` > 0: the cap was cut to the room left, whether or not the thought
then reached it).

    PYTHONPATH=src python data/diag/thinking_cut_by_block_2026-11-09.py > data/diag/thinking_cut_by_block_2026-11-09.txt
"""
import glob
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

CELLS = [('gpt-oss high, cap 8,192, runs 0-4', 'data/stage2/gpt-oss-120b__high__*', range(5)),
         ('gpt-oss low, cap 8,192', 'data/stage2/gpt-oss-120b__low__*', None),
         ('Qwen3-8B thinking, cap 16,384', 'data/stage2_cap16k/qwen3-8b__thinking__*', None)]
BLOCKS = ['1-5', '6-10', '11-15', '16-20']


def records(run_dir):
    """Every parsed record of a run's attempts; torn lines skipped."""
    for path in sorted(Path(run_dir).glob('attempt_*.jsonl'), key=lambda p: int(p.stem.split('_')[1])):
        for line in path.open():
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def scan(pattern, runs):
    """{(cell, kind): {block: [(n_reasoning, cut, window_clip, prompt_len)]}}; kind 'move' or the
    probe kind. A record replayed after a requeue counts once (last write wins)."""
    out = defaultdict(lambda: defaultdict(list))
    for cell in sorted(glob.glob(pattern)):
        name = Path(cell).name
        for run in sorted(glob.glob(cell + '/run*')):
            if runs is not None and int(run[-2:]) not in runs:
                continue
            seen = {}
            for r in records(run):
                if r.get('type') == 'step':
                    key = ('move', r['session'], r['step'])
                elif r.get('type') == 'probe':
                    key = (r['kind'], r['session'], r.get('step'), r.get('t'))
                else:
                    continue
                seen[key] = r
            for key, r in seen.items():
                block = (r['session'] - 1) // 5
                out[name, key[0]][block].append((r.get('n_reasoning') or 0, bool(r.get('truncated')),
                                                 r.get('window_clip') or 0, r.get('prompt_len') or 0))
    return out


for label, pattern, runs in CELLS:
    data = scan(pattern, runs)
    print(f'\n## {label}\n')
    print('| cell | kind | sessions | n | mean tokens | p90 | cut | window shrank budget | '
          'mean tokens removed by the window | mean prompt |')
    print('|---|---|---|---|---|---|---|---|---|---|')
    for (cell, kind) in sorted(data, key=lambda k: (k[0], k[1] != 'move', k[1])):
        for b in sorted(data[cell, kind]):
            a = np.array(data[cell, kind][b], dtype=float)
            print(f'| {cell} | {kind} | {BLOCKS[b]} | {len(a)} | {a[:, 0].mean():,.0f} | '
                  f'{np.percentile(a[:, 0], 90):,.0f} | {a[:, 1].mean():.3f} | {np.mean(a[:, 2] > 0):.3f} | '
                  f'{a[:, 2].mean():,.0f} | {a[:, 3].mean():,.0f} |')
