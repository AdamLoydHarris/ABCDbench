# -*- coding: utf-8 -*-
"""
Created on Tue Oct 27 2026

@author: aharris

Judge validation (Stage 2). `sample` draws the reports Adam labels by hand, blind to model, mode,
hint and session; `kappa` scores each judge against those labels.

- The sample is spread over cells and session quarters, one distinct text at a time, so the
  many identical "I have no idea." reports do not fill it.
- The blind sheet holds only an id and the report; the key file maps ids back to reports.
  Neither is ever overwritten.
- Kappa (Cohen) per rubric claim, for 'knows the rule' (claims 1-4) and for 'no hypothesis',
  overall and per family: the plan's check that the judge does not favour one family.

    python -m abcdbench.analysis.labels sample data/stage2 --n 100
    python -m abcdbench.analysis.labels kappa data/judge/labels_v1.csv \
        data/judge/stage2,data/judge/stage2_cap16k
    python -m abcdbench.analysis.labels kappa data/judge/labels_v2.csv \
        data/judge/stage2,data/judge/stage2_cap16k,data/judge/stage2_uncapped

Since 2026-12-03 the judges write one file per run root (judge.output_path), so `kappa` takes a
comma list of judge directories and merges each judge's files in that order: a later directory
wins on a shared key (stage2_cap16k over the 8,192 Qwen3-8B thinking cells of stage2, which the
sheet never drew). It also prints the agreement between every two judges (judge_agreement), the
stand-in while the hand labels are missing.
"""
# %%
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from abcdbench.judge import KNOWS_RULE, RUBRIC, collect_reports

CLAIMS = list(RUBRIC) + ['no_hypothesis']


def sample(items, n=100, seed=0):
    """n reports with distinct texts, drawn in turn from each (cell, session quarter) group."""
    rng = np.random.default_rng(seed)
    groups = {}
    for item in items:
        groups.setdefault((item['key'][0], (item['key'][2] - 1) // 5), []).append(item)
    order = [groups[g] for g in sorted(groups)]
    for g in order:
        rng.shuffle(g)
    rng.shuffle(order)
    out, seen = [], set()
    while len(out) < n and any(order):
        for g in order:
            while g and ' '.join(g[-1]['report'].lower().split()) in seen:
                g.pop()
            if g and len(out) < n:
                item = g.pop()
                seen.add(' '.join(item['report'].lower().split()))
                out.append(item)
    return out


def write_sheet(chosen, sheet):
    """The blind sheet (id, report, one empty column per claim) and its key file beside it."""
    sheet = Path(sheet)
    keys = sheet.with_name(sheet.stem + '_keys.json')
    assert not sheet.exists() and not keys.exists(), f'{sheet} exists: choose a new version'
    sheet.parent.mkdir(parents=True, exist_ok=True)
    with open(sheet, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['id', 'report'] + CLAIMS + ['note'])
        for i, item in enumerate(chosen):
            w.writerow([i, item['report']] + [''] * (len(CLAIMS) + 1))
    keys.write_text(json.dumps({i: item['key'] for i, item in enumerate(chosen)}, indent=1))


TRUE, FALSE = ('1', 'y', 'yes', 'true', 'x'), ('0', 'n', 'no', 'false', '-')


def read_labels(sheet):
    """key -> {claim: bool} from a filled sheet; '1', 'y', 'yes', 'true', 'x' are true and '0',
    'n', 'no', 'false', '-' false. A row with every claim blank is not labelled yet and is left
    out; a row with some claims blank, or another value, stops (neon audit 2026-12-01, 1.2.4:
    blanks were read as false, so an unlabelled sheet gave kappa against all-false)."""
    sheet = Path(sheet)
    keys = json.loads(sheet.with_name(sheet.stem + '_keys.json').read_text())
    out = {}
    with open(sheet, newline='') as f:
        for row in csv.DictReader(f):
            cells = {c: row[c].strip().lower() for c in CLAIMS}
            if not any(cells.values()):
                continue
            bad = [c for c, v in cells.items() if v not in TRUE + FALSE]
            assert not bad, f'row {row["id"]}: claims {bad} blank or unreadable'
            labels = {c: v in TRUE for c, v in cells.items()}
            labels['knows_rule'] = all(labels[c] for c in KNOWS_RULE)
            out[tuple(keys[row['id']])] = labels
    return out


def kappa(a, b):
    """Cohen's kappa of two boolean sequences; nan when chance agreement is 1."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    po = np.mean(a == b)
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return np.nan if pe == 1 else (po - pe) / (1 - pe)


def kappa_table(labels, verdicts, family):
    """Rows (group, claim, n, kappa): 'all' and each family, for every claim and knows_rule.
    `verdicts`: key -> verdict dict (None = unparsed, counted as a miss on every claim: the
    judge's value is taken as the opposite of the label; it was False, which agreed with every
    negative label, neon audit 2026-12-01, 1.2.3)."""
    rows = []
    keys = [k for k in labels if k in verdicts]
    for group in ['all'] + sorted({family(k) for k in keys}):
        ks = [k for k in keys if group == 'all' or family(k) == group]
        for claim in CLAIMS + ['knows_rule']:
            human = [labels[k][claim] for k in ks]
            judge = [(not labels[k][claim]) if verdicts[k] is None else bool(verdicts[k].get(claim))
                     for k in ks]
            rows.append((group, claim, len(ks), kappa(human, judge)))
    return rows


def as_labels(verdicts):
    """One judge's verdicts in the form of hand labels (key -> {claim: bool}), parsed ones only,
    so a second judge can be scored against them with kappa_table."""
    return {k: {c: bool(v.get(c)) for c in CLAIMS + ['knows_rule']}
            for k, v in verdicts.items() if v is not None}


def merged_verdicts(dirs, name, with_root=False):
    """key -> verdict for judge file `name` across `dirs`, later directories winning. With
    with_root, keys are (root, cell, run, session), the root being the directory's name, as in
    labels_v2_keys.json (2026-12-03), so nothing is merged across roots."""
    from abcdbench.spatial import read_records
    out = {}
    for d in dirs:
        path = Path(d) / name
        if path.exists():
            out.update({((Path(d).name,) if with_root else ()) + tuple(r['key']): r['verdict']
                        for r in read_records(path)})
    return out


def main():
    from abcdbench.config import load

    ap = argparse.ArgumentParser(description='Hand-label sample and judge kappa.')
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('sample')
    s.add_argument('runs', help='comma list of run roots')
    s.add_argument('--n', type=int, default=100)
    s.add_argument('--sheet', default='data/judge/labels_v1.csv')
    k = sub.add_parser('kappa')
    k.add_argument('sheet')
    k.add_argument('judges', help='comma list of judge output directories, merged in order')
    a = ap.parse_args()

    if a.cmd == 'sample':
        chosen = sample(collect_reports(a.runs.split(',')), a.n)
        write_sheet(chosen, a.sheet)
        print(f'{len(chosen)} reports in {a.sheet}')
        return
    models = load()['models']
    labels = read_labels(a.sheet)
    with_root = bool(labels) and len(next(iter(labels))) == 4          # labels_v2 keys carry the root
    cell = 1 if with_root else 0
    family = lambda key: models[key[cell].split('__')[0]]['family']     # noqa: E731
    dirs = a.judges.split(',')
    names = sorted({p.name for d in dirs for p in Path(d).glob('*__*.jsonl')})
    judges = {name: merged_verdicts(dirs, name, with_root) for name in names}
    for name, verdicts in judges.items():
        print(f'\n{name}\n\n| group | claim | n | kappa |\n|---|---|---|---|')
        for group, claim, n, kap in kappa_table(labels, verdicts, family):
            print(f'| {group} | {claim} | {n} | {kap:.2f} |')
    for i, x in enumerate(names):
        for y in names[i + 1:]:
            print(f'\n{x} vs {y}\n\n| group | claim | n | kappa |\n|---|---|---|---|')
            for group, claim, n, kap in kappa_table(as_labels(judges[x]), judges[y], family):
                print(f'| {group} | {claim} | {n} | {kap:.2f} |')


if __name__ == '__main__':
    main()
