"""Copy of uncapped_blocks_2026-11-20.py restricted to gpt-oss runs 0-3 (1 Dec: run 4 still running). Rewards per session and cut share by 5-session block, uncapped vs capped twin, sessions both completed.
Fast: regex on the head of each step line (no full JSON parse of the thought)."""
import re, json
from pathlib import Path
import numpy as np
ROOT = Path('/ceph/behrens/adam_harris/Taskspace_abstraction_LLM/ABCDbench')
UNC = ROOT / 'data/stage2_uncapped'
CAPPED = {'gpt-oss-120b': ROOT / 'data/stage2', 'qwen3-8b': ROOT / 'data/stage2_cap16k'}
STEP = re.compile(r'^\{"type": "step", "session": (\d+), "step": (\d+), .*?"reward": (\d+), .*?"n_reasoning": (\d+), "truncated": (true|false)')
END = re.compile(r'^\{"type": "session_end", "session": (\d+)')
def scan(run):
    steps, ends = {}, set()
    for f in run.glob('attempt_*.jsonl'):
        with open(f) as fh:
            for line in fh:
                h = line[:1500]
                m = STEP.match(h)
                if m:
                    k, t, r, n, c = m.groups(); steps[(int(k), int(t))] = (int(r), int(n), c == 'true'); continue
                m = END.match(h)
                if m: ends.add(int(m.group(1)))
    return steps, ends
out = {}
for cell in sorted(UNC.glob('gpt-oss*')):
    model = cell.name.split('__')[0]
    rows = {b: {'u': [], 'c': [], 'cu': [], 'cc': [], 'nu': [], 'nc': []} for b in range(4)}
    for run in sorted(cell.glob('run0[0-3]')):
        su, eu = scan(run); sc, ec = scan(CAPPED[model] / cell.name / run.name)
        for k in sorted(eu & ec):
            b = (k - 1) // 5
            for tag, s in (('u', su), ('c', sc)):
                v = [s[(k, t)] for t in range(1, 76)]
                rows[b][tag].append(sum(x[0] for x in v))
                rows[b]['c' + tag] += [x[2] for x in v]; rows[b]['n' + tag] += [x[1] for x in v]
    out[cell.name] = rows
    print(cell.name.replace('__rowcol', ''))
    print('  block | sessions | rewards unc vs cap | cut unc vs cap | mean thought unc vs cap')
    for b, r in rows.items():
        if r['u']:
            print(f"  s{5*b+1}-{5*b+5} | {len(r['u'])} | {np.mean(r['u']):.1f} vs {np.mean(r['c']):.1f} | "
                  f"{np.mean(r['cu']):.3f} vs {np.mean(r['cc']):.3f} | {np.mean(r['nu'])/1e3:.1f}k vs {np.mean(r['nc'])/1e3:.1f}k")
