"""Compare two Stage 2 freezes cell by cell (LOG 2026-11-05): sessions, rewards per session, the
verbal zero-shot stats, say-vs-do, recall and the cap/bump counts, with the figures' own stats
functions. Used after lane 0 (Qwen3 8B CoT H3) was cancelled, to find which page numbers move.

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


if __name__ == '__main__':
    main()
