# -*- coding: utf-8 -*-
"""
Created on Fri Dec 4 2026

@author: aharris

Merge the two blind grades of the paper-knowledge probe (RUBRIC.md; graders A and B, Claude Opus
5.5 subagents, A in item order, B in reverse), list their disagreements, apply the adjudication
file if present, and freeze per-model results with the cloze scores.

  facts credited : the facts both graders credit, or the adjudicated set; facts the question itself
                   gives are dropped (GIVEN below), so a model gets no credit for repeating it.
  specific facts : those a guess from the question would rarely hit (SPECIFIC).

    python data/diag/paper_probe_merge_2026-12-04.py            # disagreements
    python data/diag/paper_probe_merge_2026-12-04.py --freeze results/paper_probe_2026-12-04.json
"""
import argparse
import json
from pathlib import Path

D = Path('data/diag/paper_probe_grading_2026-12-04')
FACTS = ['mice', 'maze', 'grid_3x3', 'four_sequence', 'loop', 'locations_change', 'zero_shot',
         'd_to_a', 'mfc', 'goal_progress', 'buffers', 'sleep', 'no_state_cells']
GIVEN = {'paper': set(),
         'task': {'mice', 'four_sequence'},               # "trained mice on an 'ABCD' task"
         'first_trial': {'mice', 'four_sequence', 'zero_shot'},   # "first trial ... inferred"
         'neural': set()}
SPECIFIC = ['grid_3x3', 'loop', 'locations_change', 'd_to_a', 'goal_progress', 'buffers', 'sleep',
            'no_state_cells']
REAL = ['paper', 'task', 'first_trial', 'neural']
FAKE = ['fake_invented', 'fake_real_authors']
ORDER = ['qwen3-0.6b', 'qwen3-1.7b', 'qwen3-4b', 'qwen3-8b', 'qwen3-14b', 'qwen3-32b',
         'gpt-oss-120b', 'gemma3-1b', 'gemma3-4b', 'gemma3-12b', 'gemma3-27b', 'llama3.2-1b',
         'llama3.2-3b', 'llama3.1-8b', 'llama3.3-70b']


def read(name):
    return {r['id']: r for r in map(json.loads, (D / name).read_text().splitlines()) if r}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--freeze', default=None)
    a = ap.parse_args()
    key = json.loads((D / 'key.json').read_text())
    A, B = read('grades_A.jsonl'), read('grades_B.jsonl')
    assert set(A) == set(B) == set(key), 'grades incomplete'
    adj = read('adjudicated.jsonl') if (D / 'adjudicated.jsonl').exists() else {}
    dis, merged = [], {}
    agree = {'stance': 0, 'describes': 0, 'facts': 0}
    for i in sorted(key):
        a_, b_ = A[i], B[i]
        fa, fb = set(a_['facts']), set(b_['facts'])
        same = {'stance': a_['stance'] == b_['stance'],
                'describes': a_.get('describes_study') == b_.get('describes_study'),
                'facts': fa == fb}
        for k, v in same.items():
            agree[k] += v
        if not all(same.values()):
            dis.append({'id': i, **key[i], 'A': a_, 'B': b_})
        m = adj.get(i)
        merged[i] = {**key[i],
                     'stance': m['stance'] if m else (a_['stance'] if same['stance'] else None),
                     'describes_study': (m.get('describes_study') if m else
                                         (a_.get('describes_study') if same['describes'] else None)),
                     'facts': sorted(m['facts'] if m else fa & fb),
                     'facts_either': sorted(fa | fb),
                     'false': (m.get('false') if m else None) or sorted(set(a_['false'])
                                                                       | set(b_['false'])),
                     'adjudicated': bool(m)}
    n = len(key)
    print(f'agreement over {n} items: stance {agree["stance"]}, describes_study '
          f'{agree["describes"]}, facts {agree["facts"]}; {len(dis)} items differ')
    for x in dis:
        diffs = []
        if x['A']['stance'] != x['B']['stance']:
            diffs.append(f"stance {x['A']['stance']}/{x['B']['stance']}")
        if x['A'].get('describes_study') != x['B'].get('describes_study'):
            diffs.append(f"describes {x['A'].get('describes_study')}/{x['B'].get('describes_study')}")
        fa, fb = set(x['A']['facts']), set(x['B']['facts'])
        if fa != fb:
            diffs.append(f'A only {sorted(fa - fb)} B only {sorted(fb - fa)}')
        print(x['id'], x['model'], x['prompt_id'], '|', '; '.join(diffs),
              '| A:', x['A'].get('note'), '| B:', x['B'].get('note'))
    if not a.freeze:
        return
    assert all(m['stance'] is not None for m in merged.values()), 'stance disagreements left'
    cloze = json.loads(Path('data/diag/paper_probe_cloze_2026-12-04.json').read_text())
    models = []
    for mdl in ORDER:
        its = {m['prompt_id']: dict(m, id=i) for i, m in merged.items() if m['model'] == mdl}
        real = {}
        for p in REAL:
            m = its[p]
            new = [f for f in m['facts'] if f not in GIVEN[p]]
            real[p] = {'id': m['id'], 'stance': m['stance'], 'facts': new,
                       'specific': [f for f in new if f in SPECIFIC], 'false': m['false'],
                       'cut': m['cut']}
        models.append({
            'model': mdl, 'mode': next(iter(its.values()))['mode'], 'real': real,
            'fake': {p: {'id': its[p]['id'], 'stance': its[p]['stance'],
                         'describes_study': its[p]['describes_study'], 'cut': its[p]['cut']}
                     for p in FAKE},
            'cloze': {c['prompt']: {k: c[k] for k in ('echo', 'refuses', 'ngram4', 'run')}
                      for c in cloze['cloze'] if c['model'] == mdl},
            'facts_any': sorted({f for p in REAL for f in real[p]['facts']}),
            'specific_any': sorted({f for p in REAL for f in real[p]['specific']}),
            'false_n': sum(len(real[p]['false']) for p in REAL)})
    out = {'source': 'data/diag/paper_probe_2026-12-03 (sbatch/probe_paper.py; jobs 4395174/75)',
           'grading': {'rubric': str(D / 'RUBRIC.md'), 'graders': 'Claude Opus 5.5 subagents A, B',
                       'agreement': {k: f'{v}/{n}' for k, v in agree.items()},
                       'adjudicated': len(adj), 'disagreements': len(dis)},
           'facts': FACTS, 'given': {k: sorted(v) for k, v in GIVEN.items()},
           'specific': SPECIFIC, 'models': models,
           'thought_terms': cloze['thought_terms']}
    path = Path(a.freeze)
    assert not path.exists(), f'{path} exists'
    path.write_text(json.dumps(out, indent=1))
    print('->', path)
    for m in models:
        print(f"{m['model']:14s}", ' '.join(f"{p[:5]}:{m['real'][p]['stance'][:4]}/"
                                            f"{len(m['real'][p]['facts'])}/"
                                            f"{len(m['real'][p]['specific'])}" for p in REAL),
              '| fake', ' '.join(f"{int(bool(m['fake'][p]['describes_study']))}" for p in FAKE),
              '| any', m['specific_any'], '| false', m['false_n'])


if __name__ == '__main__':
    main()
