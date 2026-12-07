"""The 12-03 v2 Stage 2 freeze against the 12-03 one (LOG 2026-12-03, audit fixes): every old
session field must match, NaN in the old freeze counting as equal to null in the new one; prints
the new fields.

    python data/diag/stage2_refreeze_compare_2026-12-03_v2.py
"""
import json
import math

old = json.load(open('results/stage2_preliminary_2026-12-03.json'))
new = json.load(open('results/stage2_preliminary_2026-12-03_v2.json'))


def same(a, b):
    if isinstance(a, float) and math.isnan(a):
        return b is None
    if isinstance(a, dict):
        return isinstance(b, dict) and all(k in b and same(v, b[k]) for k, v in a.items())
    if isinstance(a, list):
        return isinstance(b, list) and len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b


n = bad = 0
new_fields, belief_new = set(), set()
for co, cn in zip(old['cells'], new['cells']):
    assert (co['root'], co['cell']) == (cn['root'], cn['cell'])
    for ro, rn in zip(co['runs'], cn['runs']):
        for so, sn in zip(ro['sessions'], rn['sessions']):
            n += 1
            bad += not same(so, sn)
            new_fields |= set(sn) - set(so)
            for bo, bn in zip(so['belief'], sn['belief']):
                belief_new |= set(bn) - set(bo)
print(f'{n} sessions; differing in an old field: {bad}')
print('new session fields:', sorted(new_fields), '; new belief fields:', sorted(belief_new))
print('reference identical:', same(old['reference'], new['reference']),
      '; new top-level keys:', sorted(set(new) - set(old)))
print('NaN tokens in new freeze:', open('results/stage2_preliminary_2026-12-03_v2.json').read().count('NaN'))
