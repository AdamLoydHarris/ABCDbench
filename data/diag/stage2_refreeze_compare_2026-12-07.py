"""The 12-07 Stage 2 freeze (gpt-oss high uncapped run 4 added; RUNS_UNCAPPED per model) against
the 12-03 v2 one: every cell, run and session of the old freeze must be unchanged in the new one;
the only additions should be run04 in the three gpt-oss uncapped cells (60 sessions), with
runs_planned 5 there and 4 for Qwen. Also lists any top-level or per-cell field that changed.

    python data/diag/stage2_refreeze_compare_2026-12-07.py
"""
import json
import math

OLD, NEW = 'results/stage2_preliminary_2026-12-03_v2.json', 'results/stage2_preliminary_2026-12-07.json'
old, new = json.load(open(OLD)), json.load(open(NEW))


def same(a, b):
    if isinstance(a, float) and math.isnan(a):
        return b is None or (isinstance(b, float) and math.isnan(b))
    if isinstance(a, dict):
        return isinstance(b, dict) and set(a) == set(b) and all(same(v, b[k]) for k, v in a.items())
    if isinstance(a, list):
        return isinstance(b, list) and len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b


key = lambda c: (c['root'], c['cell'])                          # noqa: E731
oc, nc = {key(c): c for c in old['cells']}, {key(c): c for c in new['cells']}
assert set(oc) == set(nc), (set(oc) ^ set(nc))
n = bad = 0
added = []
for k, co in oc.items():
    cn = nc[k]
    fields = {f for f in set(co) | set(cn) if f != 'runs' and not same(co.get(f), cn.get(f))}
    if fields:
        print('cell fields changed:', k[1], {f: (co.get(f), cn.get(f)) for f in sorted(fields)})
    rn = {r['run']: r for r in cn['runs']}
    for ro in co['runs']:
        for so, sn in zip(ro['sessions'], rn[ro['run']]['sessions']):
            n += 1
            bad += not same(so, sn)
        assert len(ro['sessions']) == len(rn[ro['run']]['sessions']), (k, ro['run'])
    for r in cn['runs']:
        if r['run'] not in {ro['run'] for ro in co['runs']}:
            added.append((k[1], r['run'], len(r['sessions'])))
print(f'{n} old sessions compared; differing: {bad}')
print('added runs:', added, '; sessions added:', sum(a[2] for a in added))
print('reference identical:', same(old['reference'], new['reference']))
print('top-level keys changed:', sorted(k for k in set(old) | set(new)
                                        if k not in ('cells', 'reference') and not same(old.get(k), new.get(k))))
