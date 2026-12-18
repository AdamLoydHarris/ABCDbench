"""Merge the Claude subagent judge's verdicts on gpt-oss high uncapped run 4 (LOG 2026-12-08;
batches from claude_judge_run4_prep_2026-12-08.py).

1. Checks: every id graded once by each grader (A, B), every claim a boolean, labels <= 6 words.
2. A vs B: agreement and kappa per claim on every entry.
3. Anchors: each grader against the 3 Dec final verdict (after its adjudication), per claim and
   stratum.
4. Run-4 texts where A and B differ on any claim go to disagreements.jsonl. They are settled
   by reading each one under the written rules (adjudication.jsonl: id, the claims, why);
   until that file exists the script stops here.
5. Final verdict = the graders' shared value, or the adjudicated one. Written in the 3 Dec
   format to data/judge/stage2_uncapped/claude-opus-5-5__subagent_2026-12-08.jsonl (a new file
   beside the 3 Dec one, which is left as written), with JUDGE_HASH.

    PYTHONPATH=src python data/diag/claude_judge_run4_merge_2026-12-08.py
"""
import json
import sys
from pathlib import Path

from abcdbench.analysis.labels import kappa
from abcdbench.judge import JUDGE_HASH, KNOWS_RULE, RUBRIC

DIR = Path('data/judge/claude_2026-12-08')
OUT = Path('data/judge/stage2_uncapped/claude-opus-5-5__subagent_2026-12-08.jsonl')
CLAIMS = list(RUBRIC) + ['no_hypothesis']
STAMP = {'judge': 'claude-opus-5-5', 'judge_mode': 'subagent', 'revision': None,
         'judge_hash': JUDGE_HASH}
knows = lambda v: all(v[k] for k in KNOWS_RULE)                     # noqa: E731

keys = json.loads((DIR / 'keys.json').read_text())
texts = {json.loads(x)['id']: json.loads(x)['report']
         for x in (DIR / 'input_A.jsonl').read_text().splitlines()}


def read(grader):
    fixed = DIR / f'output_{grader}_fixed.jsonl'
    path = fixed if fixed.exists() else DIR / f'output_{grader}.jsonl'
    got = {}
    for line in path.read_text().splitlines():
        if line.strip():
            v = json.loads(line)
            assert v['id'] not in got, (grader, v['id'], 'graded twice')
            got[v['id']] = v
    assert set(got) == set(keys), (grader, set(keys) ^ set(got))
    for i, v in got.items():
        assert all(isinstance(v.get(c), bool) for c in CLAIMS), (grader, i, v)
        if len(v.get('label', '').split()) > 6:
            print(f'  {grader} {i}: label over 6 words: {v["label"]!r}')
    print(f'grader {grader}: {len(got)} entries from {path.name}')
    return got


A, B = read('A'), read('B')
old = {}
for root in ('stage2', 'stage2_cap16k', 'stage2_uncapped'):
    for line in open(f'data/judge/{root}/claude-opus-5-5__subagent.jsonl'):
        rec = json.loads(line)
        old[rec['id']] = rec['verdict']


def table(title, pairs, ids):
    print(f'\n{title} (n {len(ids)})\n\n| claim | agree | kappa |\n|---|---|---|')
    out = []
    for c in CLAIMS + ['knows_rule']:
        get = knows if c == 'knows_rule' else (lambda v, c=c: v[c])
        a, b = [get(pairs[0][i]) for i in ids], [get(pairs[1][i]) for i in ids]
        agree = sum(x == y for x, y in zip(a, b))
        out.append({'claim': c, 'n': len(ids), 'agree': agree, 'kappa': float(kappa(a, b))})
        print(f'| {c} | {agree}/{len(ids)} | {kappa(a, b):.2f} |')
    return out


run4 = sorted(i for i, k in keys.items() if k['reports'])
anchor = sorted(i for i, k in keys.items() if not k['reports'])
stats = {'A_vs_B_all': table('A vs B, every entry', (A, B), sorted(keys)),
         'A_vs_B_run4': table('A vs B, run-4 texts', (A, B), run4)}
ref = {i: old[keys[i]['old_id']] for i in anchor}
for g, V in (('A', A), ('B', B)):
    stats[f'{g}_vs_3dec_anchors'] = table(f'grader {g} vs the 3 Dec final verdict, anchors',
                                          (V, ref), anchor)
    for s in ('adjudicated', 'knows_rule', 'not_knows_rule'):
        ids = [i for i in anchor if keys[i]['stratum'] == s]
        bad = [(i, c) for i in ids for c in CLAIMS if V[i][c] != ref[i][c]]
        print(f'  {g}, {s}: {len(ids)} anchors, {len(bad)} claim values differ {bad}')
same_as_old = [i for i in run4 if keys[i]['old_id']]
for i in same_as_old:
    print(f'  {i} repeats 3 Dec {keys[i]["old_id"]}: A matches old', A[i] == old[keys[i]['old_id']])

split = [i for i in run4 if any(A[i][c] != B[i][c] for c in CLAIMS)]
path = DIR / 'disagreements.jsonl'
rows = [{'id': i, 'report': texts[i], 'A': {c: A[i][c] for c in CLAIMS},
         'B': {c: B[i][c] for c in CLAIMS},
         'differ': [c for c in CLAIMS if A[i][c] != B[i][c]]} for i in split]
if path.exists():
    assert [json.loads(x) for x in path.read_text().splitlines()] == rows, f'{path} differs'
else:
    path.write_text(''.join(json.dumps(r) + '\n' for r in rows))
print(f'\n{len(split)} of {len(run4)} run-4 texts split A vs B -> {path}')
adj_path = DIR / 'adjudication.jsonl'
if split and not adj_path.exists():
    sys.exit(f'settle them in {adj_path} (id, claims, why), then rerun')
adjudicated = {}
if adj_path.exists():
    for line in adj_path.read_text().splitlines():
        if line.strip():
            v = json.loads(line)
            adjudicated[v['id']] = v
assert set(adjudicated) == set(split), set(adjudicated) ^ set(split)

recs = []
for i in run4:
    v = {c: A[i][c] for c in CLAIMS}
    if i in adjudicated:
        diff = {c for c in CLAIMS if A[i][c] != B[i][c]}
        assert set(adjudicated[i]['claims']) == diff, (i, diff)
        v.update(adjudicated[i]['claims'])
    v['label'] = A[i].get('label', '')
    v['knows_rule'] = knows(v)
    for root, cell, run, session in keys[i]['reports']:
        recs.append({'key': [cell, run, session], **STAMP, 'verdict': v,
                     'text': json.dumps({'A': A[i], 'B': B[i]}), 'id': i,
                     'adjudicated': i in adjudicated})
assert all(r['key'][1] == 'run04' for r in recs) and len(recs) == 60, len(recs)
assert not OUT.exists(), f'{OUT} exists'
OUT.write_text(''.join(json.dumps(r) + '\n' for r in recs))
print(f'{len(run4)} texts -> {len(recs)} reports -> {OUT}')
by = {}
for r in recs:
    h = r['key'][0].split('__')[2]
    s = (r['key'][2] - 1) // 5
    by.setdefault(h, [[0, 0] for _ in range(4)])
    by[h][s][0] += r['verdict']['knows_rule']
    by[h][s][1] += 1
print('\nknows_rule, run 4, by 5-session block:',
      {h: [f'{a}/{n}' for a, n in v] for h, v in sorted(by.items())})
out = DIR / 'agreement.json'
assert not out.exists()
out.write_text(json.dumps(stats))
