"""Adam's second blind label sheet (LOG 2026-12-03; Adam: "yes" to adding uncapped and borderline
reports before he labels; neon audit Q5). labels_v1 came from the capped runs, where almost no
untold report states the loop; the hard cases are elsewhere.

100 reports, distinct texts, none already in labels_v1:
  50 from the uncapped cells (gpt-oss high and Qwen3-8B thinking, H1 / H1+hyp / H3), drawn by
     labels.sample (seed 0) across cell x session quarter;
  50 borderline, by labels.sample (seed 1) over: reports whose Claude verdict the adjudication
     changed (data/judge/claude_2026-12-03/adjudicate_input_v2.jsonl + adjudication_*), and
     reports with 2 or 3 of claims 1-4 (a partial loop).
Keys carry the run root ([root, cell, run, session]: cell names repeat across roots). Why each
report was drawn is in labels_v2_strata.json, apart from the blind sheet.

    PYTHONPATH=src python data/diag/label_sheet_v2_2026-12-03.py

This script wrote the sheet in stratum order (50 uncapped, then 50 borderline), which gives the
strata away; those files were renamed labels_v2_draft_ordered*, and the sheet to label,
labels_v2.csv, is the same 100 reports shuffled (seed 20261203), with keys and strata beside it.
"""
import csv
import json
from collections import Counter
from pathlib import Path

from abcdbench.analysis.hypotheses import in_scope
from abcdbench.analysis.labels import sample, write_sheet
from abcdbench.judge import KNOWS_RULE

SHEET = Path('data/judge/labels_v2.csv')
norm = lambda t: ' '.join(t.lower().split())                          # noqa: E731
v1 = {norm(r['report']) for r in csv.DictReader(open('data/judge/labels_v1.csv', newline=''))}
reports = json.loads(Path('data/judge/reports_2026-12-03.json').read_text())
verdict = {}
for root in ('stage2', 'stage2_cap16k', 'stage2_uncapped'):
    for line in open(f'data/judge/{root}/claude-opus-5-5__subagent.jsonl'):
        r = json.loads(line)
        verdict[(root, *r['key'])] = r
DIR = Path('data/judge/claude_2026-12-03')
changed_ids = set()
for half in 'ab':
    for part in (1, 2):
        for line in (DIR / f'adjudication_{half}_part{part}.jsonl').read_text().splitlines():
            v = json.loads(line)
            if v['changed']:
                changed_ids.add(v['id'])
changed_ids |= set(json.loads((DIR / 'adjudication_rule1_clarified.json').read_text())['four_true'])

items = []
for root, its in reports.items():
    root = Path(root).name
    for it in its:
        cell, run, session = it['key']
        if not in_scope(root, cell, run) or norm(it['report']) in v1:
            continue
        v = verdict[(root, cell, run, session)]
        n14 = sum(v['verdict'][c] for c in KNOWS_RULE)
        items.append({'key': [root, cell, run, session], 'report': it['report'],
                      'uncapped': root == 'stage2_uncapped',
                      'adjudicated': v['id'] in changed_ids, 'partial': n14 in (2, 3)})

# labels.sample groups by (key[0], session quarter from key[2]): give it [cell-ish, run, session]
def as_sample(pool):
    return [{**x, 'key': [f"{x['key'][0]}/{x['key'][1]}", x['key'][2], x['key'][3]],
             'full': x['key']} for x in pool]


uncapped = sample(as_sample([x for x in items if x['uncapped']]), 50, seed=0)
taken = {norm(x['report']) for x in uncapped}
border_pool = [x for x in items if (x['adjudicated'] or x['partial']) and norm(x['report']) not in taken]
border = sample(as_sample(border_pool), 50, seed=1)
chosen = [{'key': x['full'], 'report': x['report']} for x in uncapped + border]
assert len({norm(x['report']) for x in chosen}) == 100
write_sheet(chosen, SHEET)
strata = {i: ('uncapped' if i < 50 else
              'borderline: ' + ', '.join(k for k in ('adjudicated', 'partial') if border[i - 50][k]))
          for i in range(100)}
(SHEET.with_name('labels_v2_strata.json')).write_text(json.dumps(strata, indent=1))
print(f'pool: {len(items)} in-scope reports not in labels_v1; borderline pool {len(border_pool)}')
print('cells:', dict(Counter(x['full'][1].split('__')[0] + '/' + x['full'][0] + '/' + x['full'][1].split('__')[2]
                              for x in uncapped + border)))
print('strata:', dict(Counter(strata.values())))
print(f'-> {SHEET}')
