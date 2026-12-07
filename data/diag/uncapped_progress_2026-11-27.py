"""Copy of uncapped_progress_2026-11-20.py for 27 Nov: steps_at_1116 now counts steps up to the 20 Nov 12:26 report; FAIL/BACK are the 24 Nov node failure (NODE_FAIL 01:12:47, back 11:58).
Same definitions as LOG 2026-11-16. Writes uncapped_progress_2026-11-27.json beside this script."""
import json
import sys
import zlib
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path('/ceph/behrens/adam_harris/Taskspace_abstraction_LLM/ABCDbench')
UNC = ROOT / 'data/stage2_uncapped'
CAPPED = {'gpt-oss-120b': ROOT / 'data/stage2', 'qwen3-8b': ROOT / 'data/stage2_cap16k'}
T16 = datetime(2026, 11, 20, 12, 26, tzinfo=timezone.utc).timestamp()
FAIL = datetime(2026, 11, 24, 1, 12, 47, tzinfo=timezone.utc).timestamp()
BACK = datetime(2026, 11, 24, 11, 58, tzinfo=timezone.utc).timestamp()


def is_loop(thought):
    t = (thought or '')[-8000:].encode()
    return len(t) > 2000 and len(zlib.compress(t)) / len(t) < 0.05


def load(run_dir):
    recs, torn, per_attempt = [], 0, []
    for path in sorted(run_dir.glob('attempt_*.jsonl'), key=lambda p: int(p.stem.split('_')[1])):
        rs = []
        for line in path.read_text().splitlines():
            try:
                rs.append(json.loads(line))
            except json.JSONDecodeError:
                torn += 1
        times = [r['time'] for r in rs if r['type'] == 'step']
        per_attempt.append((path.name, len(times), min(times) if times else None, max(times) if times else None,
                            [r for r in rs if r['type'] == 'resume']))
        recs += rs
    return recs, torn, per_attempt


def summary(recs):
    steps = [r for r in recs if r['type'] == 'step']
    keys = Counter((r['session'], r['step']) for r in steps)
    done = {r['session'] for r in recs if r['type'] == 'session_end'}
    rew = {k: sum(r['reward'] for r in steps if r['session'] == k) for k in done}
    return steps, keys, done, rew


out = {'runs': {}, 'paired': {}}
for cell in sorted(UNC.iterdir()):
    model, mode, hint, fmt = cell.name.split('__')
    pair_u, pair_c, run_means = [], [], []
    cut_u = loop_u = n_u = cut_c = loop_c = n_c = 0
    thought_u, thought_c = [], []
    for run in sorted(cell.glob('run*')):
        recs, torn, attempts = load(run)
        steps, keys, done, rew = summary(recs)
        dup = sum(v > 1 for v in keys.values())
        times = np.array([r['time'] for r in steps])
        before_fail = times[times < FAIL]
        after_back = times[times >= BACK]
        out['runs'][f'{cell.name}/{run.name}'] = {
            'steps': len(keys), 'sessions_done': len(done), 'attempts': len(attempts), 'torn': torn,
            'dup_steps': dup, 'steps_at_1116': int((times <= T16).sum()),
            'last_step_before_fail_h': (FAIL - before_fail.max()) / 3600 if len(before_fail) else None,
            'steps_since_back': int(len(after_back)),
            'last_step_utc': datetime.fromtimestamp(times.max(), timezone.utc).isoformat(timespec='minutes'),
            'resume_after_outage': [a[4][0] for a in attempts if a[2] and a[2] >= BACK - 3600 * 11 and a[4]][:1],
        }
        # capped twin, same run and sessions
        twin = CAPPED[model] / cell.name / run.name
        crecs = [json.loads(l) for f in sorted(twin.glob('attempt_*.jsonl')) for l in f.read_text().splitlines()
                 if l.strip().startswith('{') and l.strip().endswith('}')]
        csteps, _, cdone, crew = summary(crecs)
        common = sorted(done & cdone)
        pair_u += [rew[k] for k in common]
        pair_c += [crew[k] for k in common]
        if common:
            run_means.append((np.mean([rew[k] for k in common]), np.mean([crew[k] for k in common]), len(common)))
        su = [r for r in steps if r['session'] in common]
        sc = [r for r in csteps if r['session'] in common]
        n_u += len(su); n_c += len(sc)
        cut_u += sum(bool(r['truncated']) for r in su); cut_c += sum(bool(r['truncated']) for r in sc)
        loop_u += sum(bool(r['truncated']) and is_loop(r.get('thought')) for r in su)
        loop_c += sum(bool(r['truncated']) and is_loop(r.get('thought')) for r in sc)
        thought_u += [r['n_reasoning'] for r in su]; thought_c += [r['n_reasoning'] for r in sc]
    d = np.array(pair_u) - np.array(pair_c)
    out['paired'][cell.name] = {
        'sessions': len(pair_u), 'unc': float(np.mean(pair_u)), 'cap': float(np.mean(pair_c)),
        'higher': int((d > 0).sum()), 'ties': int((d == 0).sum()),
        'p': float(wilcoxon(pair_u, pair_c).pvalue) if (d != 0).sum() > 0 else None,
        'cut_u': cut_u / n_u, 'loop_u': loop_u / n_u, 'cut_c': cut_c / n_c, 'loop_c': loop_c / n_c,
        'thought_u': float(np.mean(thought_u)), 'thought_c': float(np.mean(thought_c)),
        'runs': [[round(a, 1), round(b, 1), n] for a, b, n in run_means]}
    print(cell.name, 'done', flush=True)

Path(sys.argv[0]).with_name('uncapped_progress_2026-11-27.json').write_text(json.dumps(out, indent=1, default=str))
