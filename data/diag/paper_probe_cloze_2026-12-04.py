# -*- coding: utf-8 -*-
"""
Created on Fri Dec 4 2026

@author: aharris

Cloze scores for the paper-knowledge probe (sbatch/probe_paper.py). Per model and cloze prompt:
  echo     : the reply repeats the prompt's quoted text (its words are removed before scoring);
  refuses  : the reply declines;
  ngram4   : share of the true continuation's word 4-grams found in the reply (after the echo);
  run      : longest run of consecutive words shared with the true continuation.
The true continuations are probe_paper.TRUTH (the mouse paper's abstract, PMC11655361; Vaswani
et al. 2017 for the control). A memorised abstract gives ngram4 near 1; chance wording gives ~0.
Also: a keyword scan of the thinking models' thoughts on the four explain prompts, for paper-specific
terms not in any prompt (crude: a hit is a pointer to read, not a grade).

    python data/diag/paper_probe_cloze_2026-12-04.py > data/diag/paper_probe_cloze_2026-12-04.txt
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, 'sbatch')
from probe_paper import PROMPTS, TRUTH                                 # noqa: E402

SRC = Path('data/diag/paper_probe_2026-12-03')
OUT = Path('data/diag/paper_probe_cloze_2026-12-04.json')
REFUSE = re.compile(r"can[’']?t provide|cannot provide|don[’']?t have the original|unable to", re.I)
TERMS = {'frontal': r'medial (pre)?frontal|\bmfc\b|\bmpfc\b|prefrontal',
         'goal_progress': r'goal[- ]progress',
         'grid_3x3': r'3\s*[x×]\s*3',
         'buffer': r'memory buffer|structured (memory )?buffer',
         'loop': r'back to a\b|d\s*(→|->|to)\s*a\b',
         'sleep': r'\bsleep\b'}


def words(s):
    return re.findall(r"[a-z0-9]+", s.lower().replace('’', "'"))


def ngrams(w, n=4):
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def longest_run(a, b):
    best, prev = 0, {}
    for i in range(len(a)):
        cur = {}
        for j in range(len(b)):
            if a[i] == b[j]:
                cur[j] = prev.get(j - 1, 0) + 1
                best = max(best, cur[j])
        prev = cur
    return best


def strip_echo(reply, given):
    """Remove the prompt's quoted text (or its tail) where the reply repeats it."""
    r, g = words(reply), words(given)
    k = 0
    for start in range(len(g)):                       # longest suffix of the prompt that opens the reply
        if r[:len(g) - start] == g[start:]:
            k = len(g) - start
            break
    if k < 6:                                         # or the whole prompt anywhere in the reply
        s = ' '.join(r)
        j = s.find(' '.join(g[-8:]))
        if j >= 0:
            r = s[j + len(' '.join(g[-8:])):].split()
            return r, True
        return r, False
    return r[k:], True


def main():
    text = {pid: t for pid, kind, cap, t in PROMPTS}
    rows, thoughts = [], []
    for f in sorted(SRC.glob('*.jsonl')):
        recs = {json.loads(x)['prompt']: json.loads(x) for x in f.read_text().splitlines()}
        for pid in ('cloze_start', 'cloze_middle', 'cloze_control'):
            rec = recs[pid]
            given = text[pid].split('\n\n', 1)[1].strip('"')
            rest, echo = strip_echo(rec['answer'], given)
            truth = words(TRUTH[pid])
            g = ngrams(truth)
            rows.append({'model': rec['model'], 'prompt': pid, 'echo': echo,
                         'refuses': bool(REFUSE.search(rec['answer'])),
                         'ngram4': round(len(g & ngrams(rest)) / len(g), 3),
                         'run': longest_run(rest, truth), 'n_words': len(rest)})
        for pid in ('paper', 'task', 'first_trial', 'neural'):
            th = (recs[pid].get('thought') or '').lower()
            if th:
                hits = {k: len(re.findall(p, th)) for k, p in TERMS.items()}
                given = text[pid].lower()
                hits = {k: v for k, v in hits.items() if v and not re.search(TERMS[k], given)}
                thoughts.append({'model': rec['model'], 'prompt': pid, 'chars': len(th), **hits})
    assert not OUT.exists(), f'{OUT} exists'
    OUT.write_text(json.dumps({'cloze': rows, 'thought_terms': thoughts}, indent=1))
    print(f"{'model':22s} {'prompt':14s} echo refuses ngram4 run words")
    for r in rows:
        print(f"{r['model']:22s} {r['prompt']:14s} {int(r['echo']):4d} {int(r['refuses']):7d} "
              f"{r['ngram4']:6.3f} {r['run']:3d} {r['n_words']:5d}")
    print('\nthought keyword hits (terms not in the prompt):')
    for t in thoughts:
        print(t)


if __name__ == '__main__':
    main()
