# -*- coding: utf-8 -*-
"""
Created on Mon Oct 26 2026

@author: aharris

Zero-shot scoring. Hand-worked sessions pin the mouse-paper definitions; synthetic agents with known
signatures are the acceptance tests the matched headline must pass before any LLM data exists.
"""
from functools import lru_cache

import numpy as np
import pytest

from abcdbench.agents import AGENTS
from abcdbench.loops import draw_run
from abcdbench.score import (closure_test, first_trial, legs, run_zero_shot, stack_legs,
                             zero_shot_test, zero_shot_verdict)
from abcdbench.task import play

# goals A=2, B=6, C=8, D=4 (a diamond), start 5. After C the agent returns to A early (CA), then
# finds D and goes straight back to A (DA). Steps: A at t1, B t3, C t5, at A (no reward) t7,
# D t9, A again t11.
DIAMOND = {'goals': (2, 6, 8, 4), 'path': [5, 2, 5, 6, 9, 8, 5, 2, 1, 4, 1, 2]}


def test_first_trial_by_hand():
    s = first_trial(DIAMOND['goals'], DIAMOND['path'], min_laps=1)
    assert s['laps'] == 1 and s['included']
    assert s['faithful'] == {'DA': 1.0, 'CA': 1.0, 'BA': 0.0, 'DB': 0.0, 'DC': 0.0}
    assert s['matched'] == {'return': True, 'known': True}     # no leg goal on the way


def test_corner_loop_enters_no_matched_comparison():
    # A=1, B=3, C=9, D=7: D lies on a shortest C -> A route and A on a shortest D -> B route
    path = [5, 4, 1, 2, 3, 6, 9, 8, 7, 4, 1]
    s = first_trial((1, 3, 9, 7), path, min_laps=1)
    assert s['faithful']['DA'] == 1.0
    assert s['matched'] == {'return': False, 'known': False}


def test_wall_bumps_vanish_in_el_gaby_but_count_in_rnn_form():
    path = DIAMOND['path'][:10] + [4, 1, 2]                      # bump on D before going to A
    assert first_trial(DIAMOND['goals'], path, min_laps=1)['faithful']['DA'] == 1.0
    table = legs(DIAMOND['goals'], path)
    closure = np.flatnonzero(table['known'])[0]
    assert table['length'][closure] == 3 and table['shortest'][closure] == 2


def test_unfinished_first_return_is_excluded():
    s = first_trial(DIAMOND['goals'], DIAMOND['path'][:-1], min_laps=1)
    assert not s['included'] and s['faithful'] is None


@lru_cache(maxsize=None)
def simulate(name, n_runs=20, n_steps=75, min_laps=3, seed=0):
    rng = np.random.default_rng(seed)
    runs, tables = [], []
    for r in range(n_runs):
        sessions = [play(AGENTS[name](rng), t['goals'], t['start'], n_steps) for t in draw_run(rng)]
        runs.append(run_zero_shot(sessions, min_laps=min_laps))
        tables += [legs(s['goals'], s['path'], episode=r * 20 + i) for i, s in enumerate(sessions)]
    return runs, stack_legs(tables)


@pytest.mark.parametrize('name', ['rule_knower', 'oracle'])
def test_matched_detects_agents_that_return_to_a_after_d(name):
    runs, _ = simulate(name)
    assert zero_shot_verdict(runs)['passed']


@pytest.mark.parametrize('name, kw', [('return_to_a', {}), ('nearest_known_goal', {}),
                                      ('random_walk', {'n_runs': 40, 'min_laps': 1, 'seed': 1})])
def test_matched_is_null_for_habits_and_random_walk(name, kw):
    runs, _ = simulate(name, **kw)
    assert not zero_shot_verdict(runs)['passed']


def test_return_to_a_habit_passes_only_one_comparison():
    runs, _ = simulate('return_to_a')
    verdict = zero_shot_verdict(runs)
    assert verdict['known']['p'] < 0.05                           # after D it goes to A, as always
    assert verdict['return']['diff'] == 0                         # ...and after B and C too


def test_faithful_false_positives_are_documented():
    """If these start failing, the faithful port changed: update score.py's docstring."""
    habit, _ = simulate('return_to_a')
    walk, _ = simulate('random_walk', n_runs=40, min_laps=1, seed=1)
    for runs in (habit, walk):
        t = zero_shot_test(runs, version='faithful', comparison='return')
        assert t['diff'] > 0 and t['p'] < 0.05


def test_rnn_closure_detects_rule_knower_and_misses_oracle():
    assert closure_test(simulate('rule_knower')[1], n_perm=500)[2] < 0.05
    assert closure_test(simulate('oracle')[1], n_perm=500)[2] > 0.5   # nothing left to infer
