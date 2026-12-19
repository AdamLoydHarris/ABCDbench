# -*- coding: utf-8 -*-
"""
@author: aharris

Loading runs (attempts, orphaned probes), verbal zero-shot and belief-consistency.
"""
import asyncio

import pytest

from abcdbench.analysis.load import load_run
from abcdbench.backend import MockBackend
from abcdbench.runner import Run
from abcdbench.score import belief_consistency, verbal_first_trial

from test_runner import CFG, DyingMock, Killed, spec
from test_score import DIAMOND


def test_verbal_first_trial_reads_the_trial_1_predictions():
    # DIAMOND rewards: A t1, B t3, C t5, D t9, A t11. Said after B: 2 (A); after C: 4 (D);
    # after D: 6 (B).
    said = {1: 6, 3: 2, 5: 4, 9: 6}
    v = verbal_first_trial(DIAMOND['goals'], DIAMOND['path'], said)
    assert v == {'DA': 0.0, 'CA': 0.0, 'BA': 1.0, 'DB': 1.0, 'DC': 0.0}
    assert verbal_first_trial(DIAMOND['goals'], DIAMOND['path'], {3: 2, 5: 4}) is None


def test_belief_consistency_follows_the_path_not_the_reward():
    # after D (t9, at node 4) the agent predicts 2 = A and walks 4 -> 1 -> 2: consistent, correct
    # after C (t5, at node 8) it predicts 2, though D=4 is next, and walks 8 -> 5 -> 2: consistent, wrong
    said = {5: 2, 9: 2}
    rows = {r['step']: r for r in belief_consistency(DIAMOND['goals'], DIAMOND['path'], said)}
    # strict fields: d, reachable, followed (on the cell exactly d steps later, no
    # bump), chance (shortest paths / 4^d: 4 -> 2 has 2 of 16; 8 -> 2 one of 16)
    assert rows[9] == {'step': 9, 'cell': 2, 'correct': True, 'here': False, 'consistent': True,
                       'd': 2, 'reachable': True, 'followed': True, 'chance': 0.125}
    assert rows[5] == {'step': 5, 'cell': 2, 'correct': False, 'here': False, 'consistent': True,
                       'd': 2, 'reachable': True, 'followed': True, 'chance': 0.0625}
    rows = belief_consistency(DIAMOND['goals'], DIAMOND['path'], {5: 6})
    assert rows[0]['consistent'] is False                          # it walked to 2, not 6


def test_belief_consistency_leaves_out_the_cell_just_rewarded():
    # after C (t5) the agent stands on 8 and predicts 8: met at distance 0 whatever it does next
    rows = belief_consistency(DIAMOND['goals'], DIAMOND['path'], {5: 8})
    assert rows == [{'step': 5, 'cell': 8, 'correct': False, 'here': True, 'consistent': None,
                     'd': 0, 'reachable': True, 'followed': None, 'chance': None}]


def test_followed_is_strict_and_chance_is_a_random_walks():
    """A bump on the way: consistent (bumps collapsed) but not followed; too few steps left: not
    reachable, not followed."""
    from abcdbench.score import walk_chance
    goals, path = (2, 6, 8, 4), [5, 2, 2, 3]                      # A at t1, bump at t2, then 3
    rows = belief_consistency(goals, path, {1: 3})
    assert rows[0]['consistent'] is True and rows[0]['followed'] is False
    rows = belief_consistency(goals, [5, 2, 3], {1: 9})            # 2 -> 9 needs 3 steps, 1 left
    assert rows[0]['reachable'] is False and rows[0]['followed'] is False
    assert walk_chance(1, 2) == 0.25 and walk_chance(1, 9) == 6 / 256 and walk_chance(5, 5) == 1


@pytest.mark.parametrize('die_after', [7, 33])
def test_load_drops_orphaned_probes_of_killed_attempts(tmp_path, die_after):
    s = spec()
    ref = Run(s, MockBackend(), CFG, tmp_path / 'ref')
    asyncio.run(ref.play())
    with pytest.raises(Killed):
        asyncio.run(Run(s, DyingMock(die_after), CFG, tmp_path / 'cut').play())
    resumed = Run(s, MockBackend(), CFG, tmp_path / 'cut')
    asyncio.run(resumed.play())
    a, b = load_run(ref.dir), load_run(resumed.dir)
    for x, y in zip(a['sessions'], b['sessions']):
        assert x['path'] == y['path'] and x['complete'] and y['complete']
        assert x['predictions'] == y['predictions']
        assert x['rule']['text'] == y['rule']['text']


def test_judge_prompt_and_parsing():
    from abcdbench.judge import judge_prompt, parse_verdict
    text = judge_prompt('Rewards  appear at four\ncells in a loop.')
    assert 'Rewards appear at four cells in a loop.' in text and '"label"' in text
    reply = ('Reasoning... {"fixed_set": true, "fixed_order": true, "cycles": true, "four": true, '
             '"changes": false, "no_hypothesis": false, "label": "loop of four"}')
    v = parse_verdict(reply)
    assert v['knows_rule'] and not v['changes']
    assert parse_verdict('{"fixed_set": "yes"}') is None


def test_latency_first_and_stable():
    from abcdbench.analysis.measures import latency
    assert latency({1: False, 2: True, 3: False, 4: True, 5: True}) == (2, 4)
    assert latency({1: False, 2: False}) == (None, None)


def test_run_measures_on_a_mock_run(tmp_path):
    from abcdbench.analysis.measures import run_measures
    run = Run(spec(), MockBackend(), CFG, tmp_path)
    asyncio.run(run.play())
    loaded = load_run(run.dir)
    verdicts = {k: {'knows_rule': k >= 2, 'changes': k >= 3} for k in (1, 2, 3)}
    m = run_measures(loaded, verdicts, min_laps=1)
    assert len(m['rewards_per_session']) == 3 and m['latency'] == (2, 2)
    assert m['latency_changes'] == (3, None)
    assert m['before_after']['first_correct_session'] == 2
    assert all(r['context'] for r in m['recall'])


def test_recall_after_a_rewardless_session_is_unknown():
    from abcdbench.analysis.measures import recall_row
    goals = (7, 6, 9, 2)
    probe = lambda cell: {'cell': cell, 'prompt_len': 500}                # noqa: E731
    dry = {'session': 2, 'goals': goals, 'path': [3, 2, 1], 'recall': probe('unknown')}
    assert recall_row(dry) == {'session': 2, 'rewarded': False, 'correct': True, 'context': 500}
    wet = {'session': 1, 'goals': goals, 'path': [5, 4, 7, 8], 'recall': probe(7)}
    assert recall_row(wet)['rewarded'] and recall_row(wet)['correct']
    assert not recall_row({**wet, 'recall': probe('unknown')})['correct']
    assert not recall_row({**dry, 'recall': None})['correct']


# %% uncapped freeze

def test_session_parts_by_hand():
    """DIAMOND: rewards at t1 (A=2), t3, t5, t9 (D=4), t11 (A again, a known leg of 2 = shortest)."""
    from abcdbench.analysis.measures import known_excess, prev_goal_visits, trial1_steps
    goals, path = DIAMOND['goals'], DIAMOND['path']
    assert trial1_steps(goals, path) == 9
    assert trial1_steps(goals, path[:9]) is None
    assert known_excess(goals, path) == (1, 0.0)
    # last session's goals 5, 9, 1, 3: arrivals on 5 (t2, t6), 9 (t4), 1 (t8, t10)
    assert prev_goal_visits(goals, (5, 9, 1, 3), path) == 5
    assert prev_goal_visits(goals, goals, path) == 0
    assert prev_goal_visits(goals, None, path) is None
    from abcdbench.analysis.stage2 import parts
    assert parts(goals, path, (5, 9, 1, 3))['arrivals'] == 11       # every step changes cell
    assert parts(goals, [5, 5, 2], None)['arrivals'] == 1           # a wall bump is no arrival


def test_is_loop():
    from abcdbench.analysis.measures import is_loop
    assert is_loop('(1,1) -> (1,2) -> ' * 1000)
    assert not is_loop('short')
    rng = __import__('numpy').random.default_rng(0)
    assert not is_loop(''.join(rng.choice(list('abcdefghij NESW,.'), 9000)))


def test_freeze_reads_uncapped_cells_as_their_own(tmp_path, monkeypatch):
    """A cell whose header hash says '-uncapped' freezes with cap 'uncapped' and reads
    its model's RUNS_UNCAPPED runs; a capped cell keeps its cap; prelim.cell finds each without
    collision."""
    from abcdbench.analysis import stage2
    from abcdbench.analysis.stage2 import cell_rows
    from abcdbench.plotting.prelim import cell
    monkeypatch.setitem(stage2.RUNS_UNCAPPED, 'mock', 4)
    n = stage2.RUNS_UNCAPPED['mock']
    for run in range(n + 1):
        asyncio.run(Run(spec(run=run, seed=run), MockBackend(), {**CFG, 'hash': 'h-uncapped'},
                        tmp_path / 'unc').play())
    asyncio.run(Run(spec(), MockBackend(), CFG, tmp_path / 'cap').play())
    unc = cell_rows(tmp_path / 'unc' / 'mock__action__H1__numbered')
    cap = cell_rows(tmp_path / 'cap' / 'mock__action__H1__numbered')
    assert unc['cap'] == 'uncapped' and unc['runs_planned'] == n
    assert [r['run'] for r in unc['runs']] == [f'run{i:02d}' for i in range(n)]
    assert cap['cap'] is None and cap['config_hash'] == 'test' and unc['yarn'] is None
    rows = unc['runs'][0]['sessions']
    assert rows[0]['prev_goal_visits'] is None and isinstance(rows[1]['prev_goal_visits'], int)
    assert {'prompt_len', 'thought', 'loops', 'trial1_steps', 'known_legs', 'n_known',
            'known_excess', 'arrivals'} <= set(rows[0])
    cells = {(c['model'], c['mode'], c['hint'], c['cap']): c for c in (unc, cap)}
    assert cell(cells, 'mock', 'action', 'H1') is cap
    assert cell(cells, 'mock', 'action', 'H1', cap='uncapped') is unc


def test_first_da_by_hand():
    """DIAMOND: D (node 4) at t9, A (node 2) at t11 by 4-1-2: a shortest D->A leg (2
    steps); faithful CA 1, BA 0. Cut at D: no time for the leg (None). After D, 4 steps that
    never reach A: a failure (0), with no fifth reward for the controls."""
    from abcdbench.analysis.measures import first_da
    g, p = DIAMOND['goals'], DIAMOND['path']
    assert first_da(g, p) == {'da': 1.0, 'ca_ba': 0.5}
    assert first_da(g, p[:10]) == {'da': None, 'ca_ba': None}
    assert first_da(g, p[:10] + [5, 6, 5, 8]) == {'da': 0.0, 'ca_ba': None}
    assert first_da(g, p[:5]) == {'da': None, 'ca_ba': None}
    assert first_da(g, p[:10] + [5, 4, 1, 2]) == {'da': 0.0, 'ca_ba': 0.5}   # A by a detour


def test_freeze_reads_longer_session_cells_with_their_own_references(tmp_path, monkeypatch):
    """A cell whose header hash says '-steps<N>' freezes with n_steps N and RUNS_STEPS[N] runs;
    a 75-step cell has no n_steps key (a 75-step freeze is unchanged). The reference agents
    played at 150 steps earn more per session than at 75."""
    import numpy as np
    from abcdbench.analysis import stage2
    from abcdbench.analysis.stage2 import cell_rows, n_steps_of, reference
    monkeypatch.setitem(stage2.RUNS_STEPS, 30, 2)
    cfg = {**CFG, 'protocol': {**CFG['protocol'], 'n_steps': 30}, 'hash': 'h-steps30'}
    for run in range(3):
        asyncio.run(Run(spec(run=run, seed=run), MockBackend(), cfg, tmp_path / 'long').play())
    asyncio.run(Run(spec(), MockBackend(), CFG, tmp_path / 'plain').play())
    long = cell_rows(tmp_path / 'long' / 'mock__action__H1__numbered')
    plain = cell_rows(tmp_path / 'plain' / 'mock__action__H1__numbered')
    assert long['n_steps'] == 30 and long['runs_planned'] == 2 and len(long['runs']) == 2
    assert all(s['steps'] == 30 for r in long['runs'] for s in r['sessions'])
    assert 'n_steps' not in plain and plain['runs_planned'] == 10
    assert [n_steps_of(h) for h in ('ed45ce625ad3-uncapped', 'a03-steps150', 'x')] == [75, 150, 75]
    r75, r150 = reference(n_runs=2), reference(n_runs=2, n_steps=150)
    for name in stage2.REFERENCE:
        assert np.mean(r150[name]) > 1.5 * np.mean(r75[name])


def test_search_execution_reads_the_sessions_own_length():
    """loop_report: a session that finds all four at step 20 has 55 steps left at 75 and 130 at
    150; the ideal and the oracle grow with the session, and a missed search counts as the
    session's length."""
    from abcdbench.analysis.loop_report import MEASURES, search_execution
    short = search_execution('run00', 1, {'trial1_steps': 20, 'rewards': 10, 'steps': 75})
    long = search_execution('run00', 1, {'trial1_steps': 20, 'rewards': 10, 'steps': 150})
    assert long['ideal'] > short['ideal'] and long['oracle'] > short['oracle']
    assert long['execution'] < short['execution']
    assert MEASURES['trial1_steps'][1]({'trial1_steps': None, 'steps': 150}) == 150
