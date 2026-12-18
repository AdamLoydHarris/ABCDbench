# -*- coding: utf-8 -*-
"""
@author: aharris

The rule-report analysis (analysis/hypotheses.py): masking keeps the idea and drops the session's
coordinates; the scope matches the Stage 2 freeze; the k rule, theme order and the run-level
measures on cases worked by hand.
"""
import numpy as np

from abcdbench.analysis import hypotheses as hy


def test_mask_drops_coordinates_and_steps_not_ideas():
    assert hy.mask('Cycle (3,1) → (2, 3) → back.') == 'Cycle a cell → a cell → back.'
    assert hy.mask('from row 2, column 2 to row 2 column 3') == 'from a cell to a cell'
    assert hy.mask('only in column 3, at steps 10-20') == 'only in column N, at step N'
    assert hy.mask('four  locations\nin order') == 'four locations in order'


def test_scope_matches_the_freeze_and_the_label_sheet():
    assert hy.in_scope('data/stage2', 'gpt-oss-120b__high__H1__rowcol', 'run04')
    assert not hy.in_scope('data/stage2', 'gpt-oss-120b__high__H1__rowcol', 'run05')
    assert not hy.in_scope('data/stage2', 'qwen3-8b__thinking__H1__rowcol', 'run00')   # 8,192
    assert hy.in_scope('data/stage2_cap16k', 'qwen3-8b__thinking__H1__rowcol', 'run03')
    assert hy.in_scope('data/stage2_uncapped', 'gpt-oss-120b__high__H3__rowcol', 'run04')
    assert not hy.in_scope('data/stage2_uncapped', 'gpt-oss-120b__high__H3__rowcol', 'run05')
    assert not hy.in_scope('data/stage2_uncapped', 'qwen3-8b__thinking__H3__rowcol', 'run04')
    assert hy.in_scope('data/stage2', 'qwen3-8b__cot__H3__rowcol', 'run09')
    assert hy.arm('data/stage2_uncapped', 'qwen3-8b__thinking__H1__rowcol') == \
        ('qwen3-8b', 'thinking', 'uncapped')
    assert set(hy.ARMS) == set(hy.ARM_LABEL)


def test_k_rule_and_theme_order():
    curve = [{'k': 4, 'silhouette': 0.10, 'stability': 0.95},
             {'k': 5, 'silhouette': 0.14, 'stability': 0.70},     # best but unstable
             {'k': 6, 'silhouette': 0.12, 'stability': 0.85},
             {'k': 7, 'silhouette': 0.12, 'stability': 0.90}]     # tie: the smaller k
    assert hy.choose_k(curve) == 6
    assert hy.by_size(np.array([2, 2, 2, 0, 1, 1])).tolist() == [0, 0, 0, 2, 1, 1]


def test_persistence_and_flows_by_hand():
    rows = [{'root': 'stage2', 'cell': 'qwen3-8b__cot__H1__rowcol', 'run': 'run00',
             'session': s, 'theme': t} for s, t in zip(range(1, 21), [0] * 10 + [1] * 10)]
    p = {(tuple(x['arm']), x['hint']): x for x in hy.persistence(rows)}
    assert np.isclose(p[('qwen3-8b', 'cot', None), 'H1']['mean'], 18 / 19)
    f = hy.flows(rows)
    assert sum(x['n'] for x in f) == 15                      # 3 block pairs x 5 sessions
    assert [x for x in f if x['from_block'] == 1 and x['from'] == 0][0]['to'] == 1
    s = [x for x in hy.shares(rows, 2) if x['arm'] == ['qwen3-8b', 'cot', None]
         and x['hint'] == 'H1' and x['block'] == '1-20' and x['theme'] == 1][0]
    assert s['mean'] == 0.5 and s['runs'] == 1


def test_clusters_found_on_separated_points():
    rng = np.random.default_rng(0)
    X = np.concatenate([rng.normal(c, 0.05, (40, 60)) for c in np.eye(60)[:3] * 3])
    Z = hy.reduce(X, dims=10)
    curve = hy.k_curve(Z, ks=range(2, 6), n_boot=4)
    assert hy.choose_k(curve) == 3


def test_ungraded_reports_leave_a_judges_measures_and_unparsed_ones_count_as_misses():
    rows = [{'root': 'r', 'cell': 'm__x__H3__f', 'run': 'run00', 'session': s} for s in (1, 2, 3)]
    yes, no = {'knows_rule': True}, {'knows_rule': False}
    verdicts = {'a': {('r', 'm__x__H3__f', 'run00', 1): {'verdict': None},
                      ('r', 'm__x__H3__f', 'run00', 2): {'verdict': no},
                      ('r', 'm__x__H3__f', 'run00', 3): {'verdict': yes}},
                'b': {('r', 'm__x__H3__f', 'run00', 1): {'verdict': yes}}}
    hy.attach_verdicts(rows, verdicts)
    assert rows[0]['judge'] == {'a': None, 'b': yes} and rows[2]['judge'] == {'a': yes}
    assert [r['session'] for r in hy.graded(rows, 'b')] == [1]
    assert hy.judge_counts(rows, verdicts) == ({'a': 1, 'b': 0}, {'a': 0, 'b': 2})
    assert hy.latency(hy.graded(rows, 'a'), 'a')[0]['first'] == 3     # unparsed s1 is a miss
    assert hy.latency(hy.graded(rows, 'b'), 'b')[0]['first'] == 1


def test_judge_verdicts_join_a_judges_files_and_refuse_overlap(tmp_path, monkeypatch):
    import json
    import pytest
    monkeypatch.setattr(hy, 'JUDGES', {'j': ('a.jsonl', 'b.jsonl')})
    (tmp_path / 'stage2_uncapped').mkdir()
    rec = lambda run: json.dumps({'key': ['c', run, 1], 'verdict': {'four': True}})  # noqa: E731
    (tmp_path / 'stage2_uncapped' / 'a.jsonl').write_text(rec('run00') + '\n')
    (tmp_path / 'stage2_uncapped' / 'b.jsonl').write_text(rec('run04') + '\n')
    v = hy.judge_verdicts(tmp_path)['j']
    assert set(v) == {('stage2_uncapped', 'c', 'run00', 1), ('stage2_uncapped', 'c', 'run04', 1)}
    (tmp_path / 'stage2_uncapped' / 'b.jsonl').write_text(rec('run00') + '\n')
    with pytest.raises(AssertionError):
        hy.judge_verdicts(tmp_path)
