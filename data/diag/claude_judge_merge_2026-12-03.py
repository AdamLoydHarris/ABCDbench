"""Merge the Claude subagent judge's verdicts (LOG 2026-12-03) into judge.py's per-root format:
data/judge/<root>/claude-opus-5-5__subagent.jsonl, one record per report (a distinct text's
verdict goes to every report with that text), with judge.py's JUDGE_HASH (the same prompt and
rubric). Checks every id is graded and every claim is a boolean. Test-retest: the 40 texts
graded twice, in two batches, give per-claim agreement and kappa (first grading kept).

    PYTHONPATH=src python data/diag/claude_judge_merge_2026-12-03.py
"""
import json
from pathlib import Path

from abcdbench.analysis.labels import kappa
from abcdbench.judge import JUDGE_HASH, KNOWS_RULE, RUBRIC

DIR = Path('data/judge/claude_2026-12-03')
CLAIMS = list(RUBRIC) + ['no_hypothesis']
STAMP = {'judge': 'claude-opus-5-5', 'judge_mode': 'subagent', 'revision': None,
         'judge_hash': JUDGE_HASH}

keys = json.loads((DIR / 'keys.json').read_text())
repeats = set(json.loads((DIR / 'repeats.json').read_text()))
first, second, problems = {}, {}, []
for b in range(8):
    inputs = [json.loads(x)['id'] for x in (DIR / f'input_{b}.jsonl').read_text().splitlines()]
    got = {}
    for part in (1, 2, 3):
        fixed = DIR / f'output_{b}_part{part}_fixed.jsonl'
        path = fixed if fixed.exists() else DIR / f'output_{b}_part{part}.jsonl'
        for line in path.read_text().splitlines():
            if line.strip():
                v = json.loads(line)
                got[v['id']] = v
    missing = [i for i in inputs if i not in got]
    if missing or set(got) - set(inputs):
        problems.append((b, len(missing), len(set(got) - set(inputs))))
    for i in inputs:
        v = got.get(i)
        if v is None or not all(isinstance(v.get(c), bool) for c in CLAIMS):
            problems.append((b, i, 'bad verdict'))
            continue
        (second if i in first else first)[i] = v
print('problems:', problems or 'none')
assert set(first) == set(keys), (len(first), len(keys))
# adjudication (data/diag/claude_judge_adjudicate_prep_2026-12-03_v2.py): one written rule per
# edge phrasing, applied to the first grading; the batch outputs are left as written
candidates = [json.loads(x) for x in (DIR / 'adjudicate_input_v2.jsonl').read_text().splitlines()]
adjudicated = {}
for half in 'ab':
    names = [f'adjudication_{half}.jsonl', f'adjudication_{half}_part1.jsonl',
             f'adjudication_{half}_part2.jsonl']
    for name in names:
        fixed = DIR / name.replace('.jsonl', '_fixed.jsonl')
        path = fixed if fixed.exists() else DIR / name
        if path.exists():
            for line in path.read_text().splitlines():
                if line.strip():
                    v = json.loads(line)
                    adjudicated[v['id']] = v
assert {c['id'] for c in candidates} == set(adjudicated), 'adjudication incomplete'
raw = {i: dict(v) for i, v in first.items()}
changed = {}
for c in candidates:
    a = adjudicated[c['id']]
    assert set(a['claims']) == set(c['current']) and all(isinstance(x, bool) for x in a['claims'].values())
    for claim, value in a['claims'].items():
        if first[c['id']][claim] != value:
            changed[claim] = changed.get(claim, 0) + 1
        first[c['id']][claim] = value
clarified = json.loads((DIR / 'adjudication_rule1_clarified.json').read_text())['four_true']
for i in clarified:                      # rule 1 clarified (adjudicators A and B split)
    if first[i]['four'] is not True:
        first[i]['four'] = True
        changed['four'] -= int(raw[i]['four'] is True)
print('adjudicated', len(adjudicated), 'statements; values changed per claim:', changed,
      f'(after setting {len(clarified)} back to four = true)')
before = sum(all(raw[i][k] for k in KNOWS_RULE) for i in raw)
after = sum(all(first[i][k] for k in KNOWS_RULE) for i in first)
print(f'distinct texts stating the loop (claims 1-4): {before} before, {after} after')
n = 0
by_root = {}
for i, v in first.items():
    verdict = {c: v[c] for c in CLAIMS}
    verdict['label'] = v.get('label', '')
    verdict['knows_rule'] = all(verdict[c] for c in KNOWS_RULE)
    for root, cell, run, session in keys[i]:
        by_root.setdefault(root, []).append({'key': [cell, run, session], **STAMP,
                                             'verdict': verdict, 'text': json.dumps(raw[i]),
                                             'id': i, 'adjudicated': i in adjudicated})
        n += 1
for root, recs in by_root.items():
    path = Path('data/judge') / root / 'claude-opus-5-5__subagent.jsonl'
    path.parent.mkdir(parents=True, exist_ok=True)
    assert not path.exists(), f'{path} exists'
    path.write_text(''.join(json.dumps(r) + '\n' for r in recs))
    print(path, len(recs))
print(f'{len(first)} texts -> {n} reports')
print(f'\ntest-retest, {len(second)} texts graded twice\n\n| claim | agree | kappa |\n|---|---|---|')
retest = []
for c in CLAIMS + ['knows_rule']:
    get = (lambda v: all(v[k] for k in KNOWS_RULE)) if c == 'knows_rule' else (lambda v, c=c: v[c])
    a = [get(raw[i]) for i in second]               # grader consistency: before adjudication
    b = [get(second[i]) for i in second]
    agree = sum(x == y for x, y in zip(a, b))
    retest.append({'claim': c, 'n': len(a), 'agree': agree, 'kappa': float(kappa(a, b)),
                   'share_first': sum(a) / len(a)})
    print(f'| {c} | {agree}/{len(a)} | {kappa(a, b):.2f} |')
out = DIR / 'retest.json'
assert not out.exists()
out.write_text(json.dumps(retest))
