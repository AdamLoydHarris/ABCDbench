"""The rule-report numbers the pages quote, from a hypotheses freeze: run on the 12-04 freeze it must
reproduce the 4 Dec pages (record "Rule reports" section), then on the 12-18 freeze it gives the new
values. Judges: Claude (primary), Llama 3.3 70B, gpt-oss-120b low; a report a judge never graded
has no entry for it (12-18_v2 freeze on), so per-judge shares are over the reports it graded.

    python data/diag/hypotheses_page_numbers_2026-12-18.py results/hypotheses_2026-12-04.json
"""
import json
import sys
from collections import Counter, defaultdict

import numpy as np

f = json.load(open(sys.argv[1]))
R = f['reports']
J = ['claude', 'llama', 'gpt-oss']
UNTOLD = ('H1', 'H1+hyp')
fam = lambda r: 'gpt-oss' if r['model'].startswith('gpt-oss') else 'qwen'   # noqa: E731
arm = lambda r: (r['model'], r['mode'], r['cap'])                           # noqa: E731
UNC = ('gpt-oss-120b', 'high', 'uncapped')


def kr(r, j):
    v = r['judge'].get(j)
    return None if v is None else bool(v.get('knows_rule'))


print(f"reports {len(R)}, distinct texts {len({r['report'] for r in R})}, k {f['k']}")
print('unparsed', f.get('judge_unparsed'), 'ungraded', f.get('judge_ungraded'))

print('\nkappa, all reports both judges parsed (pair: claim kappa (n))')
for row in f['agreement']:
    if row['group'] == 'all' and row['claim'] in ('knows_rule', 'cycles', 'four', 'changes', 'no_hypothesis'):
        print(f"  {row['pair']:20s} {row['claim']:14s} {row['kappa']:.2f} (n {row['n']})")
nh = [row['kappa'] for row in f['agreement'] if row['claim'] == 'no_hypothesis' and row['group'] != 'all']
print(f"  no_hypothesis kappa by family: {min(nh):.2f}-{max(nh):.2f}")

all3 = [r for r in R if all(kr(r, j) is not None for j in J)]
same = sum(len({kr(r, j) for j in J}) == 1 for r in all3)
print(f'\nall three give the same knows_rule: {same} of {len(all3)} ({same / len(all3):.0%})')
cn = [r for r in all3 if not kr(r, 'claude') and kr(r, 'llama') and kr(r, 'gpt-oss')]
four = [r for r in cn if r['model'] == 'qwen3-8b' and r['hint'] == 'H3'
        and not r['judge']['claude']['four'] and r['judge']['llama']['four'] and r['judge']['gpt-oss']['four']]
print(f'Claude no, both local yes: {len(cn)}; of them Qwen H3 with "four" the difference: {len(four)}')

print('\nuntold uncapped gpt-oss: share of reports stating the loop, runs ever stating, per judge')
for j in J:
    g = [r for r in R if arm(r) == UNC and r['hint'] in UNTOLD and kr(r, j) is not None]
    runs = defaultdict(list)
    for r in g:
        runs[(r['hint'], r['run'])].append(kr(r, j))
    print(f"  {j:8s} {np.mean([kr(r, j) for r in g]):.2f} (n {len(g)}), runs ever stating "
          f"{sum(any(v) for v in runs.values())} of {len(runs)}")

print('\nuntold runs never stating (latency first = 21), per judge')
for j in J:
    lat = [x for x in f['latency'][j] if x['hint'] in UNTOLD]
    print(f"  {j:8s} {sum(x['first'] == 21 for x in lat)} of {len(lat)}")
lat = [x for x in f['latency']['claude'] if x['hint'] in UNTOLD and x['first'] < 21]
for x in sorted(lat, key=lambda x: (tuple(map(str, x['arm'])), x['hint'], x['run'])):
    print(f"    {x['arm']} {x['hint']} {x['run']}: first {x['first']}, first of two {x['first_of_two']}")

print('\nself-preference: gpt-oss judge minus Llama judge, knows_rule pass rate, by subject family')
for F in ('gpt-oss', 'qwen'):
    g = [r for r in R if fam(r) == F and kr(r, 'llama') is not None and kr(r, 'gpt-oss') is not None]
    print(f"  {F:8s} {np.mean([kr(r, 'gpt-oss') for r in g]) - np.mean([kr(r, 'llama') for r in g]):+.3f} (n {len(g)})")

print('\nno idea: share per judge; Claude yes and gpt-oss no')
for j in J:
    g = [r for r in R if r['judge'].get(j) is not None]
    print(f"  {j:8s} {np.mean([bool(r['judge'][j]['no_hypothesis']) for r in g]):.3f}")
ny = [r for r in R if r['judge'].get('claude') and r['judge'].get('gpt-oss')
      and r['judge']['claude']['no_hypothesis'] and not r['judge']['gpt-oss']['no_hypothesis']]
print(f"  Claude yes, gpt-oss no: {len(ny)}; Qwen action-only {sum(r['mode'] == 'action' for r in ny)}")

print('\nthemes: k curve, robustness')
for c in f['k_curve']:
    print(f"  k {c['k']:2d} sil {c['silhouette']:.3f} stab {c['stability']:.2f} worst {c['stability_min']:.2f}")
print('  robustness', {k: round(v, 2) for k, v in f['robustness_ari'].items()})

print('\nthemes: size, top family share, judge knows_rule (Claude), untold/told')
for t in f['themes']:
    g = [r for r in R if r['theme'] == t['id']]
    top = Counter(fam(r) for r in g).most_common(1)[0]
    print(f"  {t['id'] + 1:2d} {t['name'] or '':46s} n {t['n']:3d}  top family {top[0]} {top[1] / len(g):.2f}  "
          f"knows_rule {t['judge']['claude']['knows_rule']:.2f}  untold {sum(r['hint'] in UNTOLD for r in g)}")

print('\nleading untold theme per arm (pooled H1 and H1+hyp reports), and told loop-theme share')
loop = [t['id'] for t in f['themes'] if t['judge']['claude']['knows_rule'] >= 0.8]
for a in sorted({arm(r) for r in R}, key=str):
    for hints in (UNTOLD, ('H1',), ('H1+hyp',)):
        g = [r for r in R if arm(r) == a and r['hint'] in hints]
        c = Counter(r['theme'] for r in g).most_common(2)
        print(f"  {str(a):42s} {'+'.join(hints):10s} n {len(g):3d}: " +
              ', '.join(f"theme {t + 1} {n / len(g):.2f}" for t, n in c))
    g = [r for r in R if arm(r) == a and r['hint'] == 'H3']
    print(f"  {str(a):42s} H3         loop themes {np.mean([r['theme'] in loop for r in g]):.2f}")

print('\npersistence: same theme next session, mean over runs')
for p in f['persistence']:
    print(f"  {str(tuple(p['arm'])):42s} {p['hint']:7s} {p['mean']:.2f} ({p['runs']} runs)")
g = [r for r in R if arm(r) == UNC and r['hint'] == 'H1+hyp']
print('uncapped gpt-oss H1+hyp: theme shares', {t + 1: round(n / len(g), 2) for t, n in Counter(r['theme'] for r in g).most_common(3)})
