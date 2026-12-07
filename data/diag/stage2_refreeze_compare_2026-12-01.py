"""Compare two Stage 2 freezes cell by cell (LOG 2026-11-05): sessions, rewards per session, the
verbal zero-shot stats, say-vs-do, recall and the cap/bump counts, with the figures' own stats
functions. Used after lane 0 (Qwen3 8B CoT H3) was cancelled, to find which page numbers move.
Copy of 2026-12-01 for the freeze with the uncapped cells: also checks that every old session
field (and the reference agents) is identical in the new freeze, and lists the new fields.

    PYTHONPATH=src python data/diag/stage2_refreeze_compare_2026-11-05.py \
        results/stage2_preliminary_2026-11-03.json results/stage2_preliminary_2026-11-05.json
"""
import sys

import numpy as np

from abcdbench.plotting import fig_say_do, fig_verbal_zero_shot
from abcdbench.plotting.prelim import load, sessions


def summary(c):
    ss = sessions(c)
    v = fig_verbal_zero_shot.stats(c)
    b = fig_say_do.stats(c)
    rec = [s['recall'] for s in ss if s['recall'] and s['recall']['rewarded']]
    steps = sum(s['steps'] for s in ss)
    cut = sum(s['cut'] for s in ss)
    bc, bf = sum(s['bumps_cut'] for s in ss), sum(s['bumps_finished'] for s in ss)
    return {'sessions': len(ss), 'rewards': np.mean([s['rewards'] for s in ss]),
            'verbal_n': v['n'], 'DA': v['DA'], 'return': v['return'], 'known': v['known'],
            'eligible': v['eligible'], 'verbal_p': v['p'],
            **{f'say_{k}': x for k, x in b.items() if k != 'ci'},
            'recall_n': len(rec), 'recall_correct': sum(r['correct'] for r in rec),
            'steps': steps, 'cut': cut, 'bumps_cut': bc, 'bumps_finished': bf}


def main():
    old, new = (load(p)[1] for p in sys.argv[1:3])
    for key in sorted(new, key=str):
        a, b = summary(old[key]) if key in old else {}, summary(new[key])
        moved = {k: (a.get(k), x) for k, x in b.items()
                 if not (isinstance(x, float) and np.isnan(x) and isinstance(a.get(k), float)
                         and np.isnan(a.get(k))) and a.get(k) != x}
        print(key, 'unchanged' if not moved else '')
        for k, (x, y) in moved.items():
            print(f'    {k}: {x} -> {y}')
    raw(*sys.argv[1:3])


def raw(old_path, new_path):
    """Every field of every old session row, and the reference agents, unchanged in the new freeze."""
    import json
    o, n = (json.loads(open(p).read()) for p in (old_path, new_path))
    assert o['reference'] == n['reference'], 'reference agents changed'
    new = {(c['root'], c['cell']): c for c in n['cells']}
    rows = fields = 0
    added = set()
    for c in o['cells']:
        d = new[c['root'], c['cell']]
        assert [r['run'] for r in c['runs']] == [r['run'] for r in d['runs']], c['cell']
        for r, q in zip(c['runs'], d['runs']):
            for a, b in zip(r['sessions'], q['sessions'], strict=True):
                for k, v in a.items():
                    same = v == b[k] or (v != v and b[k] != b[k])
                    assert same, (c['cell'], r['run'], a['session'], k, v, b[k])
                    fields += 1
                added |= set(b) - set(a)
                rows += 1
    print(f'raw check: {rows} old session rows, {fields} fields, all identical; reference '
          f'agents identical; new session fields: {sorted(added)}; new cells: '
          f'{sorted(k[1] for k in new if k[0] not in {c["root"] for c in o["cells"]})}')


if __name__ == '__main__':
    main()
