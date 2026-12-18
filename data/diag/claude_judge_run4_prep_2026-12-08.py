"""Batches for the Claude subagent judge on gpt-oss high uncapped run 4 (LOG 2026-12-08; Adam:
"yes commit and push, then judge run 4"). Run 4 was out of scope on 3 Dec, so the Claude judge
graded none of its reports (data/judge/claude_2026-12-03 holds runs 0-3 only).

- Items: run04's rule reports in the three gpt-oss uncapped cells, from the 12-08 collect
  (data/judge/reports_2026-12-08.json), one entry per distinct whitespace-normalised text.
- Anchors: 30 distinct texts graded on 3 Dec, with their final verdicts (after the adjudication
  rules), mixed in blind to check this grading against that one: 10 adjudication candidates
  (edge phrasings), 10 that state the loop and 10 that do not, drawn with seed 0 from the
  in-scope gpt-oss high uncapped reports of runs 0-3 where the stratum has enough, else from all
  in-scope reports.
- Two graders read every entry, blind (an id and the text only): A in a shuffled order (seed 0),
  B in the reverse. The four written edge-case rules of 3 Dec (data/diag/
  claude_judge_adjudicate_prep_2026-12-03_v2.py, rule 1 as clarified in adjudication_rule1_
  clarified.json) are in their instructions from the start this time.
- keys.json maps each id to its run-4 reports ([root, cell, run, session] ...) and/or the 3 Dec
  id it repeats.

    PYTHONPATH=src python data/diag/claude_judge_run4_prep_2026-12-08.py
"""
import json
from pathlib import Path

import numpy as np

from abcdbench.analysis.hypotheses import in_scope, load_reports

OUT = Path('data/judge/claude_2026-12-08')
OLD = Path('data/judge/claude_2026-12-03')
CELLS = {f'gpt-oss-120b__high__{h}__rowcol' for h in ('H1', 'H1+hyp', 'H3')}
norm = lambda t: ' '.join(t.split())                                 # noqa: E731

rows = load_reports('data/judge/reports_2026-12-08.json')
run4 = [r for r in rows if r['root'] == 'stage2_uncapped' and r['run'] == 'run04']
assert all(in_scope(r['root'], r['cell'], r['run']) for r in run4)
assert {r['cell'] for r in run4} == CELLS and len(run4) == 60, len(run4)
print('run04 reports per cell:', {c: sum(r['cell'] == c for r in run4) for c in sorted({r['cell'] for r in run4})})
texts = {}
for r in run4:
    texts.setdefault(norm(r['report']), []).append([r['root'], r['cell'], r['run'], r['session']])

# the 3 Dec grading: final verdicts per distinct text, and which texts were adjudication candidates
old_ids = json.loads((OLD / 'keys.json').read_text())
old_text = {}
for b in range(8):
    for line in (OLD / f'input_{b}.jsonl').read_text().splitlines():
        v = json.loads(line)
        old_text[v['id']] = v['report']
final = {}
for root in ('stage2', 'stage2_cap16k', 'stage2_uncapped'):
    for line in open(f'data/judge/{root}/claude-opus-5-5__subagent.jsonl'):
        rec = json.loads(line)
        final[rec['id']] = (rec['verdict'], rec['adjudicated'])
assert set(final) == set(old_ids)
repeat_of_old = {t: i for i, t in old_text.items() if t in texts}
print(f'{len(run4)} run-4 reports, {len(texts)} distinct texts; '
      f'{len(repeat_of_old)} identical to a text graded on 3 Dec')

rng = np.random.default_rng(0)
uncapped = {i for i, keys in old_ids.items() if any(k[0] == 'stage2_uncapped' for k in keys)}
strata = {
    'adjudicated': lambda i: final[i][1],
    'knows_rule': lambda i: final[i][0]['knows_rule'] and not final[i][1],
    'not_knows_rule': lambda i: not final[i][0]['knows_rule'] and not final[i][1],
}
anchors = {}
for name, test in strata.items():
    pool = sorted(i for i in uncapped if test(i) and old_text[i] not in texts)
    if len(pool) < 10:
        pool = sorted(i for i in final if test(i) and old_text[i] not in texts)
    for i in rng.choice(pool, 10, replace=False):
        anchors[str(i)] = name
print('anchors per stratum:', {s: sum(v == s for v in anchors.values()) for s in strata})

entries = [('run4', t) for t in texts] + [('anchor', a) for a in anchors]
order = list(range(len(entries)))
rng.shuffle(order)
keys, items = {}, []
for n, e in enumerate(order):
    kind, x = entries[e]
    qid = f'q{n:03d}'
    if kind == 'run4':
        keys[qid] = {'reports': texts[x], 'old_id': repeat_of_old.get(x)}
        items.append({'id': qid, 'report': x})
    else:
        keys[qid] = {'reports': [], 'old_id': x, 'stratum': anchors[x]}
        items.append({'id': qid, 'report': old_text[x]})
OUT.mkdir(parents=True, exist_ok=True)
for name, seq in (('input_A.jsonl', items), ('input_B.jsonl', items[::-1])):
    path = OUT / name
    assert not path.exists(), f'{path} exists'
    path.write_text(''.join(json.dumps(x) + '\n' for x in seq))
path = OUT / 'keys.json'
assert not path.exists()
path.write_text(json.dumps(keys, indent=1))
print(f'{len(items)} entries ({len(texts)} run-4 texts + {len(anchors)} anchors) -> {OUT}')
