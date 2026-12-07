"""Batches for the Claude subagent judge (LOG 2026-12-03; Adam: "could you use subagents as the
judge to skip the queue?"). The in-scope Stage 2 rule reports (analysis/hypotheses.in_scope),
one entry per distinct text (whitespace-normalised), shuffled (seed 0) so every batch mixes
cells, and blind: an id and the text only. 40 texts are graded twice, in two different batches,
for a test-retest check. The key file maps ids back to (root, cell, run, session).

    PYTHONPATH=src python data/diag/claude_judge_prep_2026-12-03.py
"""
import json
from pathlib import Path

import numpy as np

from abcdbench.analysis.hypotheses import in_scope, load_reports

OUT, BATCHES, REPEATS = Path('data/judge/claude_2026-12-03'), 8, 40
rows = [r for r in load_reports('data/judge/reports_2026-12-03.json')
        if in_scope(r['root'], r['cell'], r['run'])]
texts = {}
for r in rows:
    texts.setdefault(' '.join(r['report'].split()), []).append(
        [r['root'], r['cell'], r['run'], r['session']])
order = list(texts)
rng = np.random.default_rng(0)
rng.shuffle(order)
ids = {t: f'r{i:04d}' for i, t in enumerate(order)}
batches = [order[b::BATCHES] for b in range(BATCHES)]
repeat = [order[i] for i in rng.choice(len(order), REPEATS, replace=False)]
for t in repeat:                       # into the batch after its own, at a random place
    b = (order.index(t) % BATCHES + 1) % BATCHES
    batches[b].insert(int(rng.integers(len(batches[b]) + 1)), t)
for b, batch in enumerate(batches):
    path = OUT / f'input_{b}.jsonl'
    assert not path.exists()
    path.write_text(''.join(json.dumps({'id': ids[t], 'report': t}) + '\n' for t in batch))
(OUT / 'keys.json').write_text(json.dumps({ids[t]: v for t, v in texts.items()}))
(OUT / 'repeats.json').write_text(json.dumps(sorted(ids[t] for t in repeat)))
print(f'{len(rows)} reports, {len(texts)} distinct texts, batches',
      [len(b) for b in batches], f'{REPEATS} graded twice')
