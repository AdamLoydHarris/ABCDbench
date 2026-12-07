# -*- coding: utf-8 -*-
"""
Created on Mon Oct 26 2026

@author: aharris

The shared task set: every cell gets the same tasks for the same run index, and the frozen set
is balanced (skipped until configs/taskset_v1.json exists).
"""
import asyncio

import pytest

from abcdbench.backend import MockBackend
from abcdbench.runner import Run
from abcdbench.taskset import balance_report, design, load

from test_runner import CFG, spec


def test_cells_share_tasks(tmp_path):
    a = Run(spec(model='m1', mode='action', hint='H0'), MockBackend(), CFG, tmp_path / 'a')
    b = Run(spec(model='m2', mode='cot', hint='H3', arm='hypothesis', seed=99), MockBackend(), CFG,
            tmp_path / 'b')
    assert a.tasks == b.tasks


def test_design_is_valid_after_a_short_search():
    ts = design(seed=3, minutes=0.05, log_every=0)
    flat = [t for run in ts['runs'] for t in run]
    assert len(ts['runs']) == 20 and all(len(r) == 20 for r in ts['runs'])
    assert all(t['start'] not in t['goals'] and len(set(t['goals'])) == 4 for t in flat)
    assert balance_report(ts)['distinct_loops'] == 400


FROZEN = load()


@pytest.mark.skipif(FROZEN is None, reason='configs/taskset_v1.json not designed yet')
def test_frozen_set_is_balanced():
    r = balance_report(FROZEN)
    assert 41 <= r['node_role'][0] and r['node_role'][1] <= 48
    assert 19 <= r['transitions'][0] and r['transitions'][1] <= 26
    assert 41 <= r['starts'][0] and r['starts'][1] <= 48
    assert r['distinct_loops'] == 400
    for half in ('early', 'late'):
        for k, target in {1: 66.7, 2: 77.8, 3: 44.4, 4: 11.1}.items():
            assert abs(r[f'DA_distance_{half}'][k] - target) <= 2.5
    assert abs(r['return_eligible_early'] - r['return_eligible_late']) <= 0.02
    assert abs(r['known_eligible_early'] - r['known_eligible_late']) <= 0.02
    assert 19 <= r['runs_0_9_node_role'][0] and r['runs_0_9_node_role'][1] <= 26
