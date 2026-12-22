# -*- coding: utf-8 -*-
"""
Created on Mon Dec 21 2026

@author: aharris

Step 3 readout of the new-model arm (LOG 2026-12-21; jobs 4538014-19, sbatch/new_models_checks_2026-12-21.sbatch):

1. Navigation, uncapped thinking, row/column, RESTATE (data/spatial_new_2026-12-21): closed loop,
   deep (scripted 20 x 75 history) and deep150 (20 x 150). Gate as Stage 1: closed and deep >= 0.9.
2. Prefix cache on the 1-session, 12-step runner smoke (data/smoke_new_2026-12-21), as
   analysis/report.py: cached / prompt tokens over every request but the first; alarm < 0.95.
3. Natural thinking length: gpt-oss high uncapped H1 and H3 runs 0-4 replayed through each model
   (diag_natural_length.py --as_mode; 6 moves + 2 rule reports per cell x 5-session block).
   'gpt-oss' columns are gpt-oss high's own uncapped thought on the same request (logged_n).
4. Cost per run, the 2026-11-09 method (uncapped_cost_2026-11-09.py): tokens = 375 moves x the
   block's mean move thought, summed over blocks, + 20 rule reports + 20 recalls + predictions,
   each probe as long as the cell's mean rule report (recalls are shorter in every logged run, so
   this is an upper bound for them). Predictions = one per reward: shown at the random walk's
   ~91 rewards per run and at gpt-oss high uncapped's own (H1 139, H3 409; freeze 2026-12-07).
   GPU-h = tokens / the GPU's summed tokens/s in the minutes with every slot busy x the model's
   GPUs; days per run = tokens / tokens/s per call (one call at a time per run).
Reruns at other settings sit beside the first run under a tag (new_models_checks_2026-12-21_v2.sbatch):
'_pp15' = qwen3.6-35b-a3b at its card's presence_penalty 1.5 (the first run, job 4538014, used 0.0).
Every table has a Tag column ('-' = the first run).

    python data/diag/new_models_checks_readout_2026-12-21.py > data/diag/new_models_checks_readout_2026-12-21.txt
"""
# %%
import json
from pathlib import Path

import numpy as np

from abcdbench.analysis.load import load_run
from abcdbench.analysis.report import run_stats
from abcdbench.config import load

NAV = 'data/spatial_new_2026-12-21'
SMOKE = 'data/smoke_new_2026-12-21'
NAT = Path('data/diag')
DATE = '2026-12-21'


def tagged(stem):
    """(tag, folder) for the first run and every tagged rerun."""
    return [(p.name[len(Path(stem).name):] or '-', p) for p in sorted(Path(stem).parent.glob(Path(stem).name + '*'))
            if p.is_dir()]


MODELS = ['qwen3.6-35b-a3b', 'qwen3.6-27b', 'qwen3.6-27b-pp15', 'gemma4-26b-a4b', 'gemma4-31b',
          'mistral-small-4', 'deepseek-v4-flash',
          # added 2026-12-22 (missed by the 12-21 survey)
          'qwen3.8-27b', 'qwen3.8-flash-next', 'qwen4-35b-a3b', 'nemochonk-nano']
PREDICTIONS = {'random walk': {'H1': 91, 'H3': 91}, 'gpt-oss high uncapped': {'H1': 139, 'H3': 409}}
BLOCK_MOVES = 375


def model_of(key):
    """The model a natural-length key ('<model>-<mode>[ <tag>]') belongs to, or None."""
    return next((m for m in sorted(MODELS, key=len, reverse=True) if key.startswith(m + '-')), None)


def wilson(k, n, z=1.96):
    if not n:
        return float('nan'), float('nan')
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def rows(path):
    out = []
    for line in Path(path).read_text().splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def navigation():
    print('## 1. Navigation (uncapped thinking, row/column, RESTATE)\n')
    print('| Model | Tag | Mode | Form | Depth (tokens) | n | Shortest-path rate (Wilson 95%) | Thought per read: '
          'median / p90 / max | Reads cut | Invalid replies |')
    print('|---|---|---|---|---|---|---|---|---|---|')
    files = [(tag, f) for tag, d in tagged(NAV) for f in d.glob('*.jsonl')]
    for tag, f in sorted(files, key=lambda x: (MODELS.index(x[1].name.split('__')[0]), x[0], x[1].name)):
        model, mode, _, form = f.stem.split('__')
        rs = rows(f)
        if not rs:
            continue
        k = sum(r['success'] for r in rs)
        lo, hi = wilson(k, len(rs))
        n = np.array([d['n_reasoning'] for r in rs for d in r['reads']])
        cut = sum(d['truncated'] for r in rs for d in r['reads'])
        depth = sorted({r['depth'] for r in rs if r.get('depth')})
        print(f"| {model} | {tag} | {mode} | {form} | {', '.join(f'{d:,}' for d in depth) or '-'} | {len(rs)} | "
              f"{k / len(rs):.3f} ({lo:.3f}-{hi:.3f}) | {np.median(n):,.0f} / {np.percentile(n, 90):,.0f} / "
              f"{n.max():,} | {cut} of {len(n)} | {sum(r['invalid'] for r in rs)} |")
    print()


def uncached(run):
    """prompt_len - cached per step and probe after step 1: a fixed tail (new line, question, block
    rounding) means the cache works, and the hit rate is low only because smoke prompts are short."""
    out = []
    for f in sorted(run.glob('attempt_*.jsonl')):
        for line in open(f):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get('type') in ('step', 'probe') and r.get('step', 0) > 1 and 'cached' in r:
                out.append(r['prompt_len'] - r['cached'])
    return out


def cache():
    print('## 2. Prefix cache (runner smoke: H1, run 0, 1 session x 12 steps, uncapped)\n')
    print('| Cell | Tag | Steps | Prompt at the end | Cache hit (alarm < 0.95) | Uncached tokens per request, '
          'steps 2+: median / max | Thought per move, mean | Moves cut | No move |')
    print('|---|---|---|---|---|---|---|---|---|')
    for tag, root in tagged(SMOKE):
        for cell in sorted(p for p in root.glob('*') if p.is_dir()):
            for run in sorted(cell.glob('run*')):
                s = run_stats(load_run(run))
                if s is None:
                    continue
                miss = uncached(run)
                print(f"| {cell.name} | {tag} | {s['steps']} | {s['prompt_end']:,} | {s['cache_hit']:.3f} | "
                      f"{np.median(miss):.0f} / {max(miss)} | "
                      f"{s['reasoning_mean']:,.0f} | {s['capped']:.2f} | {s['no_move']:.2f} |")
    print()


def speed(rs):
    """Median tokens/s per call; summed tokens/s in the minutes with every slot busy (11-10 method)."""
    per_call = float(np.median([r['n_reasoning'] / (r['t1'] - r['t0']) for r in rs]))
    t0, t1 = min(r['t0'] for r in rs), max(r['t1'] for r in rs)
    ts = np.arange(t0, t1, 60)
    busy = np.array([sum(r['t0'] <= t < r['t1'] for r in rs) for t in ts])
    k = int(busy.max())
    rate = [sum(r['n_reasoning'] / (r['t1'] - r['t0']) for r in rs if r['t0'] <= t < r['t1'])
            for t in ts[busy == k]]
    return per_call, float(np.mean(rate)), k, int((busy == k).sum())


def natural():
    files = {}
    for f in NAT.glob(f'natural_length_*_{DATE}*.jsonl'):
        key, tag = f.name[len('natural_length_'):-len('.jsonl')].split(f'_{DATE}')
        if model_of(key):
            files[key + (tag and ' ' + tag)] = f
    print('## 3. Natural thinking length (gpt-oss high uncapped requests replayed)\n')
    print('| Model-mode | Cell | Kind | Sessions | n | Finished | Thought: median / mean / p90 / max | '
          'gpt-oss on the same requests: mean | Prompt, mean | s per call, median | Wall-bump mass | '
          'Top letter = gpt-oss |')
    print('|---|---|---|---|---|---|---|---|---|---|---|---|')
    for key in sorted(files, key=lambda k: (MODELS.index(model_of(k)), k)):
        rs = rows(files[key])
        for cell, kind, b in sorted({(r['cell'], r['type'], r['block']) for r in rs}):
            sub = [r for r in rs if (r['cell'], r['type'], r['block']) == (cell, kind, b)]
            n = np.array([r['n_reasoning'] for r in sub])
            line = (f"| {key} | {cell.split('__')[2]} | {kind} | {5 * b + 1}-{5 * b + 5} | {len(sub)} | "
                    f"{np.mean([not r['window_hit'] for r in sub]):.2f} | {np.median(n):,.0f} / {n.mean():,.0f} "
                    f"/ {np.percentile(n, 90):,.0f} / {n.max():,} | {np.mean([r['logged_n'] for r in sub]):,.0f} | "
                    f"{np.mean([r['prompt_len'] for r in sub]):,.0f} | "
                    f"{np.median([r['t1'] - r['t0'] for r in sub]):,.0f} | ")
            if kind == 'move':
                bumps = [r['bump'] for r in sub if r['bump'] is not None]
                line += (f"{np.mean(bumps):.3f} | " if bumps else '- | ') + \
                    f"{np.mean([r['top'] == r['logged_top'] for r in sub]):.2f} |"
            else:
                line += '- | - |'
            print(line)
    print()
    return files


def cost(files):
    cfg = load()
    print('## 4. Cost per run (upper bound: every probe as long as a rule report)\n')
    print('| Model-mode | Cell | Calls done | Move thought by block (k tokens) | Rule report (k) | '
          'tokens/s per call | tokens/s per GPU set (in flight, minutes) | GPUs | Predictions per run '
          '(source) | M tokens per run | GPU-h per run | Days per run |')
    print('|---|---|---|---|---|---|---|---|---|---|---|---|')
    for key, f in sorted(files.items(), key=lambda kv: (MODELS.index(model_of(kv[0])), kv[0])):
        model = model_of(key)
        gpus = cfg['models'][model].get('gpus', 1)
        rs = rows(f)
        if len(rs) < 8:
            continue
        per_call, rate, k, minutes = speed(rs)
        for hint in ('H1', 'H3'):
            sub = [r for r in rs if r['cell'].split('__')[2] == hint]
            moves = [[r['n_reasoning'] for r in sub if r['type'] == 'move' and r['block'] == b] for b in range(4)]
            if not all(moves):
                continue
            rule = np.mean([r['n_reasoning'] for r in sub if r['type'] == 'rule'] or [np.nan])
            means = [np.mean(m) for m in moves]
            for src, pred in PREDICTIONS.items():
                tokens = BLOCK_MOVES * sum(means) + (40 + pred[hint]) * rule
                print(f"| {key} | {hint} | {len(sub)} | {' / '.join(f'{m / 1e3:.1f}' for m in means)} | "
                      f"{rule / 1e3:.1f} | {per_call:.0f} | {rate:.0f} ({k}, {minutes}) | {gpus} | "
                      f"{pred[hint]} ({src}) | {tokens / 1e6:.1f} | {tokens / rate / 3600 * gpus:.0f} | "
                      f"{tokens / per_call / 86400:.1f} |")
    print()


def main():
    navigation()
    cache()
    cost(natural())


if __name__ == '__main__':
    main()
