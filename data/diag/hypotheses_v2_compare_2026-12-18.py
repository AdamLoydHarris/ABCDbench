"""results/hypotheses_2026-12-18.json (as the code stood: a report a judge never graded counted as
unparsed, i.e. a miss) against results/hypotheses_2026-12-18_v2.json (ungraded reports left out
of that judge's shares, rates and latency; counted apart as judge_ungraded). Only Llama has
ungraded reports (19 of gpt-oss uncapped run 4), so only Llama's values may differ.

    python data/diag/hypotheses_v2_compare_2026-12-18.py

The first output (_2026-12-18.txt) keyed latency rows by (cell, run), which mixes the capped and
uncapped roots (same cell names); the per-run lines there are that collision, not differences.
Fixed: keyed by (root, cell, run); output _2026-12-18_v2.txt.
"""
import json

a = json.load(open('results/hypotheses_2026-12-18.json'))
b = json.load(open('results/hypotheses_2026-12-18_v2.json'))
print('top-level keys added:', sorted(set(b) - set(a)), 'removed:', sorted(set(a) - set(b)))
same = [k for k in a if k in b and a[k] == b[k]]
print('identical:', same)
print('differ:', [k for k in a if k in b and a[k] != b[k]])
print('unparsed', a['judge_unparsed'], '->', b['judge_unparsed'], '; ungraded', b.get('judge_ungraded'))

for j in ('claude', 'gpt-oss', 'llama'):
    print(f"{j}: latency same {a['latency'][j] == b['latency'][j]}, shares same "
          f"{a['judge_shares'][j] == b['judge_shares'][j]}, theme rates same "
          f"{[t['judge'][j] for t in a['themes']] == [t['judge'][j] for t in b['themes']]}")
ra = {(r['root'], r['cell'], r['run'], r['session']): r for r in a['reports']}
diff = [k for k, r in ((k, r) for r in b['reports'] for k in [(r['root'], r['cell'], r['run'], r['session'])])
        if {j: v for j, v in ra[k]['judge'].items() if v is not None} != {j: v for j, v in r['judge'].items() if v is not None}
        or {x: y for x, y in ra[k].items() if x != 'judge'} != {x: y for x, y in r.items() if x != 'judge'}]
print('reports differing beyond the dropped None entries:', len(diff))
la = {(x['root'], x['cell'], x['run']): x for x in a['latency']['llama']}
for x in b['latency']['llama']:
    y = la[(x['root'], x['cell'], x['run'])]
    if (x['first'], x['first_of_two']) != (y['first'], y['first_of_two']):
        print('  llama latency', x['root'], x['cell'], x['run'], (y['first'], y['first_of_two']), '->', (x['first'], x['first_of_two']))
sa = {(tuple(map(str, r['arm'])), r['hint'], r['block'], r['theme']): r for r in a['judge_shares']['llama']['knows_rule']}
for r in b['judge_shares']['llama']['knows_rule']:
    s = sa[(tuple(map(str, r['arm'])), r['hint'], r['block'], r['theme'])]
    if r['theme'] == 1 and (round(s['mean'], 3), s['n']) != (round(r['mean'], 3), r['n']):
        print('  llama knows_rule share', r['arm'], r['hint'], r['block'], f"{s['mean']:.3f} (n {s['n']}) -> {r['mean']:.3f} (n {r['n']})")
