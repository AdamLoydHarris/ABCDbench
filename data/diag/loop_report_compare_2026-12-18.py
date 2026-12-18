"""The 12-18 loop report (gpt-oss uncapped run 4 in, its reports judged) against 12-03 v2: every row
outside the gpt-oss high uncapped arm must be unchanged (to 1e-9: the OLS adjusted estimates
differ by ~1e-14 when run on another node); the sessions of 12-03 unchanged and only
run04's added. Prints the gpt-oss uncapped rows old -> new for the measures the pages quote.

    python data/diag/loop_report_compare_2026-12-18.py
"""
import json
import math

OLD, NEW = 'results/loop_report_2026-12-03_v2.json', 'results/loop_report_2026-12-18.json'
a, b = json.load(open(OLD)), json.load(open(NEW))
UNCAPPED = ['gpt-oss-120b', 'high', 'uncapped']


def same(x, y):
    if isinstance(x, float) and isinstance(y, float):        # OLS on another node: ~1e-14 noise
        return math.isclose(x, y, rel_tol=1e-9, abs_tol=1e-12) or (math.isnan(x) and math.isnan(y))
    if isinstance(x, dict):
        return isinstance(y, dict) and set(x) == set(y) and all(same(v, y[k]) for k, v in x.items())
    if isinstance(x, list):
        return isinstance(y, list) and len(x) == len(y) and all(same(u, v) for u, v in zip(x, y))
    return x == y


print('top-level keys equal:', list(a) == list(b))
print('changed outside cells/sessions/say_do/zero_shot (judges: the local judges ran 4 Dec):',
      [k for k in a if k not in ('cells', 'sessions', 'say_do', 'zero_shot', 'source')
       and not same(a[k], b[k])])
for part in ('cells', 'say_do', 'zero_shot'):
    key = lambda r: (tuple(r['arm']) if isinstance(r['arm'], list) else r['arm'], r['hint'])  # noqa: E731
    old, new = {key(r): r for r in a[part]}, {key(r): r for r in b[part]}
    assert set(old) == set(new), part
    changed = [k for k in old if not same(old[k], new[k])]
    outside = [k for k in changed if 'no cap' not in str(k[0]) and list(k[0]) != UNCAPPED]
    print(f'{part}: {len(changed)} rows changed, outside gpt-oss uncapped: {outside}')
sk = lambda r: (r['root'], r['cell'], r['run'], r['session'])          # noqa: E731
so, sn = {sk(r): r for r in a['sessions']}, {sk(r): r for r in b['sessions']}
print('sessions: old', len(so), 'new', len(sn), '; old missing', len(set(so) - set(sn)),
      '; old changed', sum(not same(so[k], sn[k]) for k in so if k in sn),
      '; added', sorted({(k[1], k[2]) for k in set(sn) - set(so)}), len(set(sn) - set(so)))

print('\ngpt-oss high, no cap: old -> new')
for r in b['cells']:
    if 'no cap' not in str(r['arm']) or 'gpt-oss' not in str(r['arm']):
        continue
    o = [x for x in a['cells'] if x['arm'] == r['arm'] and x['hint'] == r['hint']][0]
    print(f"\n{r['arm']} {r['hint']}: reports {o['reports']} -> {r['reports']}, "
          f"share stating {o['share_stating']:.3f} -> {r['share_stating']:.3f}")
    for m in ('rewards', 'pred_right', 'right_walked', 'verbal_da', 'known_legs', 'trial1_steps'):
        x, y = o['next'][m], r['next'][m]
        adj = lambda v: None if v['adjusted'] is None else round(v['adjusted'], 3)  # noqa: E731
        fmt = lambda v: (f"runs_both {v['runs_both']}, diff "                      # noqa: E731
                         f"{'-' if v['diff'] is None else round(v['diff'], 3)}, + {v['positive_runs']}, "
                         f"adj {adj(v)}")
        print(f'  {m:13s} {fmt(x)}  ->  {fmt(y)}')
