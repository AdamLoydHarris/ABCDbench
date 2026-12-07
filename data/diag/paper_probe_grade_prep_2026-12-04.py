# -*- coding: utf-8 -*-
"""
Created on Fri Dec 4 2026

@author: aharris

Blind grading set for the paper-knowledge probe (sbatch/probe_paper.py, jobs 4395174/75, run
2026-12-03 22:31-23:37 UTC). The open answers (explain + control prompts: 6 per model x 15 models
= 90) are shuffled under random ids, with the model name removed; the key goes to a separate file.
The cloze prompts are scored by script (paper_probe_score_2026-12-04.py), not here.

    python data/diag/paper_probe_grade_prep_2026-12-04.py
"""
import json
import random
from pathlib import Path

SRC = Path('data/diag/paper_probe_2026-12-03')
OUT = Path('data/diag/paper_probe_grading_2026-12-04')
OUT.mkdir(parents=True, exist_ok=True)
assert not (OUT / 'items.jsonl').exists(), 'items exist: never overwritten'
items = []
for f in sorted(SRC.glob('*.jsonl')):
    for line in f.read_text().splitlines():
        r = json.loads(line)
        if r['kind'] in ('explain', 'control'):
            items.append({'model': r['model'], 'mode': r['mode'], 'prompt_id': r['prompt'],
                          'prompt': r['text'], 'answer': r['answer'], 'cut': r['answer_cut']})
random.Random(20261204).shuffle(items)
key = {}
with open(OUT / 'items.jsonl', 'w') as f:
    for i, it in enumerate(items):
        iid = f'P{i + 1:03d}'
        key[iid] = {'model': it['model'], 'mode': it['mode'], 'prompt_id': it['prompt_id'],
                    'cut': it['cut']}
        f.write(json.dumps({'id': iid, 'prompt': it['prompt'], 'answer': it['answer']}) + '\n')
(OUT / 'key.json').write_text(json.dumps(key, indent=1))
print(len(items), 'items ->', OUT)
