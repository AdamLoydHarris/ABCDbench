"""(v2: narrower claim-5 pattern) Candidates for the Claude judge's adjudication pass (LOG 2026-12-03). The 8 batch graders
read four rubric edge cases differently (their hand-back notes). The regexes below only FIND
statements that contain an edge phrasing; one adjudicator then reads each in full and re-grades
the listed claim under one written rule. Overrides go to adjudication.jsonl; the batch outputs
stay as written.

Rules (Claude's, from the judge prompt's "explicitly or unambiguously"; for Adam to revisit):
  four        exactly four locations must be asserted: "four locations/cells/positions", or a
              cycle listing exactly four cells. "Repeats every four steps" alone does not say
              four locations (steps can be moves).
  hedges      "I think" / "I believe" frame the stated rule and are not hedges; "seems",
              "appears", "may", "possibly", "likely", "not clear" hedge the claim they qualify.
  changes     true only if the reward locations themselves are said to change, be re-chosen or
              differ between sessions. "Determined by the session's starting position", only the
              order changing, or only the cycle's starting point shifting are not enough.
  no_hyp      true when no rule about where or when rewards appear is given, including "no
              rewards were seen" and "there are no rewards".

    PYTHONPATH=src python data/diag/claude_judge_adjudicate_prep_2026-12-03.py
"""
import json
import re
from pathlib import Path

DIR = Path('data/judge/claude_2026-12-03')
FIND = {
    'four': r'every (?:four|4) (?:steps|moves|turns|actions)',
    'hedges': r'\bI (?:think|believe)\b',
    # v2: only the phrasings the batch graders split on (v1 also caught every plain "each
    # session", 965 statements, nearly all clear)
    'changes': r"starting (?:position|cell|point|location)|start(?:ing)? point|"
               r'order (?:changes|varies|is different|differs)|for (?:that|this|each) session',
    'no_hyp': r'no rewards?\b|not? (?:receive|received|get|got|see|seen|observe|observed) any|'
              r'never (?:received|got|gave)|all (?:rewards|steps) (?:are|were|gave) \+?0|'
              r'have no idea|no idea|cannot determine|can.t determine|unclear|not clear',
}
CLAIMS = {'four': ['four'], 'hedges': ['fixed_set', 'fixed_order', 'cycles', 'four', 'changes'],
          'changes': ['changes'], 'no_hyp': ['no_hypothesis']}
reports = {}
for b in range(8):
    for line in (DIR / f'input_{b}.jsonl').read_text().splitlines():
        v = json.loads(line)
        reports[v['id']] = v['report']
verdicts = {}
for b in range(8):
    for part in (1, 2, 3):
        fixed = DIR / f'output_{b}_part{part}_fixed.jsonl'
        path = fixed if fixed.exists() else DIR / f'output_{b}_part{part}.jsonl'
        for line in path.read_text().splitlines():
            if line.strip():
                v = json.loads(line)
                verdicts.setdefault(v['id'], v)          # first grading (repeats: kept first)
out, counts = [], {}
for i, text in sorted(reports.items()):
    rules = [r for r, pat in FIND.items() if re.search(pat, text, re.I)]
    if rules:
        claims = sorted({c for r in rules for c in CLAIMS[r]})
        out.append({'id': i, 'report': text, 'rules': rules,
                    'current': {c: verdicts[i][c] for c in claims}})
        for r in rules:
            counts[r] = counts.get(r, 0) + 1
path = DIR / 'adjudicate_input_v2.jsonl'
assert not path.exists()
path.write_text(''.join(json.dumps(x) + '\n' for x in out))
print(len(out), 'candidates', counts)
