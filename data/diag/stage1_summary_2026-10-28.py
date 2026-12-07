"""Stage 1 summary over every model in data/spatial: completeness and stamps, then rate tables per
form (model x mode x format), then per model-mode flags (unparsed and cut shares). Read-only.

    python stage1_summary.py [data/spatial]
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

EXPECTED = {'open': 144, 'closed': 144, 'told': 20}
FMTS = ['grid', 'rowcol', 'numbered', 'natural']
ORDER = ['qwen3-0.6b', 'qwen3-1.7b', 'qwen3-4b', 'qwen3-8b', 'qwen3-14b', 'qwen3-32b', 'gemma3-1b',
         'gemma3-4b', 'gemma3-12b', 'gemma3-27b', 'llama3.2-1b', 'llama3.2-3b', 'llama3.1-8b',
         'llama3.3-70b', 'gpt-oss-120b']


def records(path):
    out = []
    for line in path.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return out


def score(r, form):
    if form == 'told':
        return np.mean(r['legs_shortest']) if r['legs_shortest'] else 0.0
    return float(r['success'])


def main(root='data/spatial'):
    cells = {}
    stamps, problems = defaultdict(Counter), []
    for path in sorted(Path(root).glob('*.jsonl')):
        model, mode, fmt, form = path.stem.split('__')
        rs = records(path)
        keys = Counter(tuple(r['key']) for r in rs)
        for r in rs:
            stamps[model][(r['prompt_hash'], r['run_hash'])] += 1
        if len(rs) != EXPECTED[form] or any(v > 1 for v in keys.values()):
            problems.append((path.stem, len(rs), sum(v > 1 for v in keys.values())))
        if form == 'open':
            un = [r['moves'] is None for r in rs]
            cut = [bool(r['truncated'] or r.get('answer_cut')) for r in rs]
        else:
            un = [a is None for r in rs for a in r['actions']]
            cut = [bool(x['truncated']) for r in rs for x in r['reads']]
        cells[model, mode, fmt, form] = dict(rate=np.mean([score(r, form) for r in rs]), n=len(rs),
                                             un=np.mean(un), cut=np.mean(cut), n_steps=len(un))
    models = [m for m in ORDER if any(k[0] == m for k in cells)]
    print('## Completeness\n')
    print('| model | files | trials | stamps (prompt, run) |\n|---|---|---|---|')
    for m in models:
        ks = [k for k in cells if k[0] == m]
        print(f"| {m} | {len(ks)} | {sum(cells[k]['n'] for k in ks)} | {len(stamps[m])}: "
              f"{', '.join(f'{p}/{r}' for p, r in stamps[m])} |")
    print(f'\nincomplete or duplicated files: {problems}\n')
    for form in ['closed', 'open', 'told']:
        print(f'## {form}: shortest-path rate' + (' per leg' if form == 'told' else '') + '\n')
        print('| model | mode | ' + ' | '.join(FMTS) + ' | mean |\n|---|---|' + '---|' * (len(FMTS) + 1))
        for m in models:
            for mode in dict.fromkeys(k[1] for k in cells if k[0] == m):
                vals = [cells.get((m, mode, f, form)) for f in FMTS]
                xs = [v['rate'] for v in vals if v]
                print(f'| {m} | {mode} | ' + ' | '.join(f"{v['rate']:.3f}" if v else '' for v in vals)
                      + f' | {np.mean(xs):.3f} |')
        print()
    print('## Flags: unparsed and cut shares, closed + told steps pooled over formats; open routes\n')
    print('| model | mode | steps | unparsed | cut | routes unparsed | routes cut |\n|---|---|---|---|---|---|---|')
    for m in models:
        for mode in dict.fromkeys(k[1] for k in cells if k[0] == m):
            st = [cells[k] for k in cells if k[:2] == (m, mode) and k[3] != 'open']
            op = [cells[k] for k in cells if k[:2] == (m, mode) and k[3] == 'open']
            n = sum(c['n_steps'] for c in st)
            un = sum(c['un'] * c['n_steps'] for c in st) / n if n else np.nan
            cut = sum(c['cut'] * c['n_steps'] for c in st) / n if n else np.nan
            ou = np.mean([c['un'] for c in op]) if op else np.nan
            oc = np.mean([c['cut'] for c in op]) if op else np.nan
            print(f'| {m} | {mode} | {n} | {un:.3f} | {cut:.3f} | {ou:.3f} | {oc:.3f} |')


if __name__ == '__main__':
    main(*sys.argv[1:])
