# -*- coding: utf-8 -*-
"""
Created on Tue Nov 10 2026

@author: aharris

Cost of uncapped Qwen3-8B thinking runs with YaRN x2 or x4 (LOG 2026-11-10), for Adam's choice.
A copy of uncapped_cost_2026-11-09.py with two changes for Qwen:

1. Sessions 1-15 are not measured with YaRN. They are rebuilt per move from the capped runs
   (data/stage2_cap16k, runs 0-3, no YaRN):
   - a thought that ends in a repetition loop (zlib of its last 8,000 characters < 0.05) runs
     to the window under no cap: window - prompt_len;
   - any other thought is scaled by r, YaRN's lengthening on the same prompts, from the
     navigation checks: r_lo = closed loop, r_hi = deep check (mean thought, paired trials);
     ones cut at 16,384 are taken as 16,384 x r (a lower bound);
   - both clipped to the window. Probes (rule, prediction, recall) are scaled by r.
   Sessions 16-20 of H1 and H3 are the natural-length diagnostic itself (60 late moves); H1+hyp
   has no diagnostic moves, so all its blocks are rebuilt.
2. speed() counts only the minutes with every slot busy. The 11-09 version took the span from
   the first to the last such minute, which for the x4 job crossed preemption gaps.

Speed is measured on late moves (prompts 25-33k), so early sessions are costed slower than they
run: the hours are an upper bound on that count.

    python data/diag/uncapped_cost_2026-11-10.py            # counts are cached beside it
"""
# %%
import json
import zlib
from pathlib import Path

import numpy as np

from abcdbench.runner import read_attempts

HERE = Path(__file__).parent
COUNTS = HERE / 'uncapped_cost_counts_2026-11-10.json'
NAT = HERE / 'natural_length_{key}_2026-11-09.jsonl'
SPATIAL = {2: 'data/spatial_yarn2_2026-11-09', 4: 'data/spatial_yarn_2026-11-09'}
PLAIN = {'closed': 'data/spatial_v3_restate', 'deep': 'data/spatial_v3_restate'}
KEYS = {2: 'qwen3-8b-yarn2', 4: 'qwen3-8b-yarn'}
CAPPED = 'data/stage2_cap16k'
CAP = 16384
STEPS_PER_BLOCK = 375
FREE_GPUS = 1            # 8 minus Adam's 4 A100 jobs minus 3 gpt-oss lanes, squeue 2026-11-10 11:41 UTC


def is_loop(thought):
    t = (thought or '')[-8000:].encode()
    return len(t) > 2000 and len(zlib.compress(t)) / len(t) < 0.05


def counts():
    """Per cell of the capped Qwen runs: every move's (block, n_reasoning, cut, loop, prompt_len),
    and the probes' mean lengths and predictions per run."""
    if COUNTS.exists():
        return json.loads(COUNTS.read_text())
    out = {}
    for cell in sorted(Path(CAPPED).glob('qwen3-8b__thinking__*')):
        hint = cell.name.split('__')[2]
        moves, probes, predictions = [], {'rule': [], 'predict': [], 'recall': []}, []
        for run in sorted(cell.glob('run*')):
            rs = read_attempts(run)
            steps = [r for r in rs if r['type'] == 'step']
            assert len(steps) == 1500, (run, len(steps))
            moves += [((r['session'] - 1) // 5, r['n_reasoning'], r['truncated'], is_loop(r['thought']),
                       r['prompt_len']) for r in steps]
            ps = [r for r in rs if r['type'] == 'probe']
            predictions.append(sum(r['kind'] == 'predict' for r in ps))
            for r in ps:
                probes[r['kind']].append(r['n_reasoning'])
        out[hint] = {'runs': len(predictions), 'predictions': float(np.mean(predictions)), 'moves': moves,
                     **{k: float(np.mean(v)) for k, v in probes.items()}}
    COUNTS.write_text(json.dumps(out))
    return out


def ratio(factor, form):
    """YaRN's lengthening: mean thought with YaRN / without, on the same trials."""
    def load(path):
        out = {}
        for line in open(path):
            r = json.loads(line)
            out[tuple(r['key'][4:])] = [x['n_reasoning'] for x in r['reads']]
        return out
    y = load(f'{SPATIAL[factor]}/qwen3-8b__thinking__rowcol__{form}-yarn.jsonl')
    p = load(f'{PLAIN[form]}/qwen3-8b__thinking__rowcol__{form}.jsonl')
    keys = set(y) & set(p)
    return np.mean([n for k in keys for n in y[k]]) / np.mean([n for k in keys for n in p[k]]), len(keys)


def speed(rows):
    """Median tokens/s per call; tokens/s summed over calls in the minutes with every slot busy."""
    per_call = float(np.median([r['n_reasoning'] / (r['t1'] - r['t0']) for r in rows]))
    t0, t1 = min(r['t0'] for r in rows), max(r['t1'] for r in rows)
    ts = np.arange(t0, t1, 60)
    busy = np.array([sum(r['t0'] <= t < r['t1'] for r in rows) for t in ts])
    k = int(busy.max())
    rate = [sum(r['n_reasoning'] / (r['t1'] - r['t0']) for r in rows if r['t0'] <= t < r['t1'])
            for t in ts[busy == k]]
    return per_call, float(np.mean(rate)), k, int((busy == k).sum())


def move_tokens(moves, block, r, window):
    out = []
    for b, n, cut, loop, plen in moves:
        if b != block:
            continue
        room = window - plen
        out.append(room if loop else min(room, (CAP if cut else n) * r))
    return np.array(out)


def cost(factor, logged):
    window = 32768 * factor
    key = KEYS[factor]
    rows = [json.loads(line) for line in NAT.with_name(NAT.name.format(key=key)).read_text().splitlines()]
    per_call, per_gpu, k, minutes = speed(rows)
    (r_lo, n_lo), (r_hi, n_hi) = ratio(factor, 'closed'), ratio(factor, 'deep')
    print(f'## YaRN x{factor}, window {window:,}\n')
    print(f'Speed: {per_call:.0f} tokens/s per call, {per_gpu:.0f} per H100 with {k} in flight '
          f'({minutes} minutes at {k}); {len(rows)} calls. YaRN lengthening r: {r_lo:.2f} (closed, '
          f'{n_lo} trials) to {r_hi:.2f} (deep, {n_hi} trials).\n')
    print('| cell | move tokens by block (s1-5, 6-10, 11-15, 16-20), r_lo-r_hi; * = diagnostic | '
          'loops in capped moves, s1-15 | M tokens per run | H100-h per run | days per run |')
    print('|---|---|---|---|---|---|')
    totals = {}
    for hint, lg in logged.items():
        mv = [[x['n_reasoning'] for x in rows if x['type'] == 'move' and x['cell'].split('__')[2] == hint
               and x['block'] == b] for b in range(4)]
        tok, cells = [], []
        for r in (r_lo, r_hi):
            means = [np.mean(mv[b]) if mv[b] else move_tokens(lg['moves'], b, r, window).mean()
                     for b in range(4)]
            tok.append(STEPS_PER_BLOCK * sum(means)
                       + r * (20 * lg['rule'] + lg['predictions'] * lg['predict'] + 20 * lg['recall']))
            cells.append(means)
        loops = np.mean([m[3] for m in lg['moves'] if m[0] < 3])
        blocks = ', '.join(f'{lo / 1e3:.1f}k*' if mv[b] else f'{lo / 1e3:.1f}-{hi / 1e3:.1f}k'
                           for b, (lo, hi) in enumerate(zip(*cells)))
        h = [t / per_gpu / 3600 for t in tok]
        d = [t / per_call / 86400 for t in tok]
        totals[hint] = (h, d)
        print(f'| {hint} | {blocks} | {loops:.3f} | {tok[0] / 1e6:.1f}-{tok[1] / 1e6:.1f} | '
              f'{h[0]:.0f}-{h[1]:.0f} | {d[0]:.1f}-{d[1]:.1f} |')
    print()
    print(f'| runs per cell | cells | H100-h | GPUs for one wave at {k} runs each | '
          f'wall on {FREE_GPUS} GPU, days |')
    print('|---|---|---|---|---|')
    for n in (4, 5):
        for chosen in (sorted(totals), [c for c in sorted(totals) if c != 'H1+hyp']):
            h = [n * sum(totals[c][0][i] for c in chosen) for i in (0, 1)]
            runs = n * len(chosen)
            waves = int(np.ceil(runs / (FREE_GPUS * k)))
            days = [waves * max(totals[c][1][i] for c in chosen) for i in (0, 1)]
            print(f"| {n} | {', '.join(chosen)} | {h[0]:,.0f}-{h[1]:,.0f} | {int(np.ceil(runs / k))} | "
                  f"~{days[0]:.0f}-{days[1]:.0f} |")
    print()


def main():
    logged = counts()
    for factor in (2, 4):
        cost(factor, logged)


if __name__ == '__main__':
    main()
