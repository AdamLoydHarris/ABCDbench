# -*- coding: utf-8 -*-
"""
Created on Tue Oct 27 2026

@author: aharris

The judge runner and its validation, on the mock backend: every rule report is graded once and a
rerun grades nothing new; the hand-label sheet is blind and never overwritten; kappa is right on
cases worked by hand.
"""
import asyncio
import csv
import json

import numpy as np
import pytest

from abcdbench.analysis.labels import kappa, kappa_table, read_labels, sample, write_sheet
from abcdbench.backend import MockBackend
from abcdbench.judge import collect_reports, grade
from test_runner import play


def test_every_report_is_graded_once(tmp_path):
    play(tmp_path / 'runs')                                    # 3 sessions: 3 rule reports
    items = collect_reports([tmp_path / 'runs'])
    assert [item['key'][2] for item in items] == [1, 2, 3]
    path, stamp = tmp_path / 'judge.jsonl', {'judge': 'mock', 'judge_hash': 'h'}
    backend = MockBackend()
    assert asyncio.run(grade(backend, 'cot', items, path, stamp)) == 3
    assert asyncio.run(grade(backend, 'cot', items, path, stamp)) == 0
    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(records) == 3 and all(isinstance(r['verdict']['cycles'], bool) for r in records)
    assert all(r['verdict']['knows_rule'] is False for r in records)   # the mock never says 'four'
    with pytest.raises(AssertionError):                        # another judge prompt: refused
        asyncio.run(grade(backend, 'cot', items, path, {**stamp, 'judge_hash': 'other'}))


def test_kappa_on_cases_worked_by_hand():
    assert kappa([1, 1, 0, 0], [1, 1, 0, 0]) == 1
    assert np.isclose(kappa([1, 1, 0, 0], [1, 0, 1, 0]), 0)
    assert np.isnan(kappa([1, 1], [1, 1]))
    # agreement 0.9; marginals 0.5 and 0.6, so chance 0.5*0.6 + 0.5*0.4 = 0.5; kappa 0.4/0.5
    assert np.isclose(kappa([1] * 5 + [0] * 5, [1] * 5 + [0] * 4 + [1]), 0.8)


def test_the_sheet_is_blind_and_kappa_reads_it_back(tmp_path):
    items = [{'key': [f'qwen3-8b__cot__H{h}__numbered', 'run00', s], 'report': f'rule {h}.{s}'}
             for h in (1, 3) for s in range(1, 21)]
    items += [{'key': ['gemma3-4b__cot__H1__numbered', 'run00', s], 'report': 'I have no idea.'}
              for s in range(1, 21)]
    chosen = sample(items, n=12)
    assert len(chosen) == 12 and len({c['report'] for c in chosen}) == 12
    assert sum(c['report'] == 'I have no idea.' for c in chosen) == 1
    sheet = tmp_path / 'labels_v1.csv'
    write_sheet(chosen, sheet)
    assert not any(word in sheet.read_text() for word in ('qwen3', 'gemma3', 'run00', '__'))
    with pytest.raises(AssertionError):
        write_sheet(chosen, sheet)

    rows = list(csv.DictReader(open(sheet, newline='')))       # Adam: 'cycles' for ids 0-5
    for row in rows:
        for c in ('fixed_set', 'fixed_order', 'cycles', 'four', 'changes', 'no_hypothesis'):
            row[c] = 'n'
        row['cycles'] = 'y' if int(row['id']) < 6 else 'n'
    with open(sheet, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    labels = read_labels(sheet)
    assert sum(v['cycles'] for v in labels.values()) == 6
    verdicts = {key: {'cycles': v['cycles']} for key, v in labels.items()}
    table = {(g, c): (n, k) for g, c, n, k in kappa_table(labels, verdicts, lambda key: 'fam')}
    assert table['all', 'cycles'] == (12, 1.0) and table['fam', 'cycles'][0] == 12


def test_same_cell_names_under_two_roots_are_both_graded(tmp_path):
    """2026-12-03: cell names repeat across roots (data/stage2 and data/stage2_uncapped), so each
    root has its own judge file; grading one root must not mark the other's reports as done."""
    from abcdbench.judge import grade_roots, output_path
    play(tmp_path / 'stage2')
    play(tmp_path / 'stage2_uncapped')
    roots = [str(tmp_path / 'stage2'), str(tmp_path / 'stage2_uncapped')]
    items = {root: collect_reports([root]) for root in roots}
    assert items[roots[0]][0]['key'] == items[roots[1]][0]['key']      # the same keys
    assert {it['root'] for it in items[roots[1]]} == {roots[1]}
    stamp, backend = {'judge': 'mock', 'judge_hash': 'h'}, MockBackend()
    asyncio.run(grade_roots(backend, 'cot', items, tmp_path / 'judge', 'mock', stamp))
    for root in roots:
        path = output_path(tmp_path / 'judge', root, 'mock', 'cot')
        assert path.parent.name == root.rsplit('/', 1)[1]
        assert len(path.read_text().splitlines()) == 3
    asyncio.run(grade_roots(backend, 'cot', items, tmp_path / 'judge', 'mock', stamp))
    assert len(output_path(tmp_path / 'judge', roots[1], 'mock', 'cot').read_text()
               .splitlines()) == 3                                     # a rerun adds nothing


def test_judge_agreement_and_merged_directories(tmp_path):
    from abcdbench.analysis.labels import as_labels, merged_verdicts
    claims = dict.fromkeys(('fixed_set', 'fixed_order', 'four', 'changes', 'no_hypothesis'), False)
    for d, cycles in (('a', True), ('b', False)):                   # b wins on the shared key
        (tmp_path / d).mkdir()
        rows = [{'key': ['c', 'run00', 1], 'verdict': {**claims, 'cycles': cycles}}]
        if d == 'a':
            rows.append({'key': ['c', 'run00', 2], 'verdict': None})
        (tmp_path / d / 'j__cot.jsonl').write_text('\n'.join(json.dumps(r) for r in rows) + '\n')
    merged = merged_verdicts([tmp_path / 'a', tmp_path / 'b'], 'j__cot.jsonl')
    assert merged[('c', 'run00', 1)]['cycles'] is False and merged[('c', 'run00', 2)] is None
    assert list(as_labels(merged)) == [('c', 'run00', 1)]                # unparsed left out


def test_parse_verdict_after_thinking():
    from abcdbench.judge import parse_verdict
    text = ('The player says {maybe} four cells. {"fixed_set": true, "fixed_order": true, '
            '"cycles": true, "four": true, "changes": false, "no_hypothesis": false, '
            '"label": "loop of four"}')
    v = parse_verdict(text)
    assert v['knows_rule'] is True and v['changes'] is False
    assert parse_verdict('{"fixed_set": "yes"}') is None


def test_gate_grades_a_spread_first(tmp_path):
    from abcdbench.judge import grade_roots, output_path
    play(tmp_path / 'stage2')
    root = str(tmp_path / 'stage2')
    items = {root: collect_reports([root])}
    stamp, backend = {'judge': 'mock', 'judge_hash': 'h'}, MockBackend()
    assert asyncio.run(grade_roots(backend, 'cot', items, tmp_path / 'j', 'mock', stamp, gate=2))
    assert len(output_path(tmp_path / 'j', root, 'mock', 'cot').read_text().splitlines()) == 3


def test_label_guards(tmp_path):
    """Neon audit 2026-12-01, 1.2.3-4 (fixed 2026-12-03): blank rows are unlabelled and left out,
    half-filled rows stop, and an unparsed verdict counts as a miss."""
    items = [{'key': ['c', 'run00', s], 'report': f'rule {s}'} for s in range(1, 5)]
    sheet = tmp_path / 'labels_v9.csv'
    write_sheet(items, sheet)
    rows = list(csv.DictReader(open(sheet, newline='')))
    claims = ('fixed_set', 'fixed_order', 'cycles', 'four', 'changes', 'no_hypothesis')
    for row in rows[:2]:
        for c in claims:
            row[c] = 'y' if c == 'cycles' else 'n'

    def save():
        with open(sheet, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(rows)
    save()
    labels = read_labels(sheet)
    assert len(labels) == 2                                     # rows 3-4 not labelled yet
    verdicts = {k: None for k in labels}                        # judge failed on both
    table = {(g, c): (n, k) for g, c, n, k in kappa_table(labels, verdicts, lambda key: 'fam')}
    assert table['all', 'fixed_set'][0] == 2
    rows[2]['cycles'] = 'y'                                     # half-filled: refused
    save()
    with pytest.raises(AssertionError):
        read_labels(sheet)


def test_judge_hash_includes_a_taxonomy(monkeypatch):
    import hashlib
    from abcdbench import judge
    base = hashlib.sha256((judge.PROMPT + json.dumps(judge.RUBRIC, sort_keys=True)).encode())
    assert judge.JUDGE_HASH == base.hexdigest()[:12] == '50da869e47c3'


def test_rooted_keys_keep_roots_apart(tmp_path):
    """labels_v2 (2026-12-03) keys carry the root: the same cell/run/session under two roots
    stays two verdicts."""
    from abcdbench.analysis.labels import merged_verdicts
    claims = dict.fromkeys(('fixed_set', 'fixed_order', 'four', 'changes', 'no_hypothesis'), False)
    for root, cycles in (('stage2', True), ('stage2_uncapped', False)):
        (tmp_path / root).mkdir()
        (tmp_path / root / 'j__cot.jsonl').write_text(json.dumps(
            {'key': ['c', 'run00', 1], 'verdict': {**claims, 'cycles': cycles}}) + '\n')
    dirs = [tmp_path / 'stage2', tmp_path / 'stage2_uncapped']
    rooted = merged_verdicts(dirs, 'j__cot.jsonl', with_root=True)
    assert rooted[('stage2', 'c', 'run00', 1)]['cycles'] is True
    assert rooted[('stage2_uncapped', 'c', 'run00', 1)]['cycles'] is False
    assert len(merged_verdicts(dirs, 'j__cot.jsonl')) == 1
