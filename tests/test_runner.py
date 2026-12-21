# -*- coding: utf-8 -*-
"""
@author: aharris

The runner on the deterministic mock backend: complete logs, fork isolation, resume after a kill
(a new attempt file, the old one untouched, the same moves), the hypothesis arm, and the restated
cell above every question (protocol.restate).
"""
import asyncio
import json
import re

import numpy as np
import pytest

from abcdbench import prompts
from abcdbench.backend import MockBackend
from abcdbench.runner import Run, read_attempts
from abcdbench.task import reward_steps

CFG = {'protocol': {'n_sessions': 3, 'n_steps': 20}, 'hash': 'test',
       'probes': {'predict_after_every_reward': True, 'rule_at_session_end': True,
                  'recall_at_session_end': True}}


def spec(**kw):
    return {'model': 'mock', 'mode': 'action', 'hint': 'H1', 'arm': 'plain', 'fmt': 'numbered',
            'run': 0, 'seed': 7, **kw}


def play(tmp, backend=None, cfg=CFG, **kw):
    backend = backend or MockBackend()
    run = Run(spec(**kw), backend, cfg, tmp)
    asyncio.run(run.play())
    return run, backend


def records(run, kind):
    return [r for r in read_attempts(run.dir) if r['type'] == kind]


def test_complete_run_logs(tmp_path):
    run, _ = play(tmp_path)
    steps = records(run, 'step')
    assert len(steps) == 60 and len(records(run, 'session_end')) == 3
    assert records(run, 'header')[0]['tasks'] == [{**t, 'goals': list(t['goals'])}
                                                  for t in run.tasks]
    for k, task in enumerate(run.tasks, start=1):
        path = [task['start']] + [r['node'] for r in steps if r['session'] == k]
        logged = [r['step'] for r in steps if r['session'] == k and r['reward']]
        assert [t for t, _ in reward_steps(task['goals'], path)] == logged
    n_rewards = sum(r['reward'] for r in steps)
    assert len([r for r in records(run, 'probe') if r['kind'] == 'predict']) == n_rewards


def test_probes_never_reach_the_main_context(tmp_path):
    with_probes = play(tmp_path / 'a')[1]
    no_probes = {**CFG, 'probes': {k: False for k in CFG['probes']}}
    without = play(tmp_path / 'b', cfg=no_probes)[1]
    acts = lambda b: [ids for kind, ids in b.calls if kind == 'act']   # noqa: E731
    assert acts(with_probes) == acts(without)


class Killed(Exception):
    pass


class DyingMock(MockBackend):
    def __init__(self, die_after):
        super().__init__()
        self.die_after = die_after

    async def act(self, mode, ids, rng):
        if sum(kind == 'act' for kind, _ in self.calls) == self.die_after:
            raise Killed
        return await super().act(mode, ids, rng)


@pytest.mark.parametrize('die_after', [7, 20, 33])
def test_resume_rebuilds_state_and_continues(tmp_path, die_after):
    reference, _ = play(tmp_path / 'ref')
    with pytest.raises(Killed):
        play(tmp_path / 'cut', backend=DyingMock(die_after))
    first = (tmp_path / 'cut' / reference.dir.relative_to(tmp_path / 'ref') / 'attempt_1.jsonl')
    before = first.read_text()
    resumed, _ = play(tmp_path / 'cut')
    assert first.read_text() == before                              # never overwritten
    assert (resumed.dir / 'attempt_2.jsonl').exists()
    key = lambda r: (r['session'], r['step'], r['action'], r['node'], r['reward'])  # noqa: E731
    assert [key(r) for r in records(resumed, 'step')] == [key(r) for r in records(reference, 'step')]
    assert records(resumed, 'session_end') == records(reference, 'session_end')


def test_hypothesis_arm_keeps_the_history_in_order(tmp_path):
    run, _ = play(tmp_path, arm='hypothesis')
    rules = {r['session']: r['report'] for r in records(run, 'probe') if r['kind'] == 'rule'}
    headers = [line for line in run.lines if 'Your hypothesis' in line]
    assert len(headers) == 2
    assert f'session 1: "{rules[1]}"' in headers[0] and f'session 2: "{rules[2]}"' in headers[1]
    text = '\n'.join(run.lines)
    assert text.index('session 1: "') < text.index('session 2: "')   # both stay, in order


class CotMock(MockBackend):
    """Rule replies carry visible reasoning, then the stated rule on the final line."""
    async def ask(self, mode, ids, kind, rng):
        reply = await super().ask(mode, ids, kind, rng)
        if kind == 'rule':
            reply.text = 'Let me think.\n' + 'Reasoning ' * 300 + '\nRewards cycle through four cells.'
        return reply


def test_cot_reports_keep_only_the_stated_rule(tmp_path):
    run, _ = play(tmp_path, backend=CotMock(), arm='hypothesis', mode='cot')
    reports = [r['report'] for r in records(run, 'probe') if r['kind'] == 'rule']
    assert reports and all(r == 'Rewards cycle through four cells.' for r in reports)
    assert not any('Reasoning' in line for line in run.lines)


def test_reports_are_clipped(tmp_path):
    class Long(MockBackend):
        async def ask(self, mode, ids, kind, rng):
            reply = await super().ask(mode, ids, kind, rng)
            reply.text = 'x' * 1000 if kind == 'rule' else reply.text
            return reply
    run, _ = play(tmp_path, backend=Long(), arm='hypothesis')
    assert all(len(r['report']) == 128 for r in records(run, 'probe') if r['kind'] == 'rule')


def test_resume_ignores_edits_the_run_cannot_feel(tmp_path):
    """A preempted run resumes after a config edit elsewhere (the whole-file hash changes), but
    not after a change to its own settings."""
    with pytest.raises(Killed):
        play(tmp_path, backend=DyingMock(25))
    resumed, _ = play(tmp_path, cfg={**CFG, 'hash': 'edited elsewhere'})
    assert len(records(resumed, 'session_end')) == 3
    with pytest.raises(Killed):
        play(tmp_path / 'b', backend=DyingMock(25))
    with pytest.raises(AssertionError, match='settings changed'):
        play(tmp_path / 'b', cfg={**CFG, 'generation': {'thinking_cap': 1}})


def test_cot_report_skips_a_closing_code_fence(tmp_path):
    run = Run(spec(mode='cot'), MockBackend(), CFG, tmp_path)
    assert run.report('thinking...\n\n```\nRewards sit at four cells in a loop.\n```') == \
        'Rewards sit at four cells in a loop.'


RESTATE = {**CFG, 'protocol': {**CFG['protocol'], 'restate': True}}


def restated_cells(calls):
    """(kind, restated cell, last cell named in the transcript, question) of every prompt."""
    out = []
    for kind, ids in calls:
        head, tail = bytes(ids[1:-1]).decode().rsplit('You are now at cell ', 1)
        cell, question = tail.split('\n', 1)
        out.append((kind, cell.rstrip('.'), re.findall(r'at cell (\d)', head)[-1], question))
    return out


def test_restate_puts_the_current_cell_above_every_question(tmp_path):
    """protocol.restate: every move and probe prompt ends with the agent's
    current cell, the same as the last position line of the transcript, then the question. The
    line never enters the transcript; the header carries the variant's own prompt hash."""
    run, backend = play(tmp_path / 'a', cfg=RESTATE, arm='hypothesis')
    seen = restated_cells(backend.calls)
    assert {kind for kind, *_ in seen} == {'act', 'predict', 'rule', 'recall'}
    for kind, cell, last, question in seen:
        assert cell == last
        assert question == (prompts.instruction('action') if kind == 'act' else
                            prompts.probe(kind, 'action'))
    assert not any('You are now' in line for line in run.lines)
    assert records(run, 'header')[0]['prompt_hash'] == prompts.RESTATE_HASH
    assert records(play(tmp_path / 'b')[0], 'header')[0]['prompt_hash'] == prompts.PROMPT_HASH


def test_a_resumed_restate_run_restates_the_replayed_cell(tmp_path):
    """The replay rebuilds the current cell: a killed run resumes with the same prompts and moves
    as an uninterrupted one. A run never switches the setting mid-run."""
    reference, _ = play(tmp_path / 'ref', cfg=RESTATE)
    with pytest.raises(Killed):
        play(tmp_path / 'cut', backend=DyingMock(33), cfg=RESTATE)
    resumed, backend = play(tmp_path / 'cut', cfg=RESTATE)
    assert all(cell == last for _, cell, last, _ in restated_cells(backend.calls))
    key = lambda r: (r['session'], r['step'], r['action'], r['node'], r['reward'])  # noqa: E731
    assert [key(r) for r in records(resumed, 'step')] == [key(r) for r in records(reference, 'step')]
    with pytest.raises(Killed):
        play(tmp_path / 'switch', backend=DyingMock(25))
    with pytest.raises(AssertionError, match='prompts changed'):
        play(tmp_path / 'switch', cfg=RESTATE)


def test_uncapped_and_yarn_overrides(tmp_path):
    """--uncapped and --yarn: no thinking cap, YaRN in the run's format, each
    stamped into config_hash and seen by Run's run_hash; guarded against misuse."""
    from types import SimpleNamespace
    from abcdbench.runner import overrides

    def cfg():
        return {**CFG, 'hash': 'h', 'generation': {'thinking_cap': 8192},
                'models': {'q': {'yarn_factor': 4.0, 'yarn_formats': ['grid']}, 'g': {}}}

    def args(**kw):
        return SimpleNamespace(**{'model': 'q', 'fmt': 'numbered', 'sessions': 0, 'steps': 0,
                                  'thinking_cap': 0, 'uncapped': False, 'yarn': False,
                                  'max_model_len': 0, 'max_active': 0, 'yarn_factor': 0, **kw})
    plain = cfg()
    overrides(args(), plain)
    c = cfg()
    model = overrides(args(uncapped=True, yarn=True, max_active=4, max_model_len=131072), c)
    assert c['generation']['thinking_cap'] is None and c['hash'] == 'h-uncapped-yarn'
    assert model['yarn_formats'] == ['grid', 'numbered'] and model['max_model_len'] == 131072
    hashes = [Run(spec(model='q', mode='thinking'), MockBackend(), x, tmp_path / str(i)).run_hash
              for i, x in enumerate((plain, c))]
    assert hashes[0] != hashes[1]
    with pytest.raises(AssertionError, match='max_active'):
        overrides(args(uncapped=True), cfg())
    with pytest.raises(AssertionError, match='exclude'):
        overrides(args(uncapped=True, thinking_cap=16384, max_active=4), cfg())
    with pytest.raises(AssertionError, match='yarn_factor'):
        overrides(args(model='g', yarn=True), cfg())
    # YaRN x2 gets its own config_hash suffix and run_hash, apart from x4
    c2 = cfg()
    model2 = overrides(args(uncapped=True, yarn=True, yarn_factor=2.0, max_active=4,
                            max_model_len=131072), c2)
    assert model2['yarn_factor'] == 2.0 and c2['hash'] == 'h-uncapped-yarn2'
    assert Run(spec(model='q', mode='thinking'), MockBackend(), c2, tmp_path / 'x2').run_hash \
        not in hashes
    with pytest.raises(AssertionError, match='needs --yarn'):
        overrides(args(yarn_factor=2.0), cfg())


def test_run_specs_take_runs_per_cell():
    """'H1:3-3' gives that cell its own runs; seeds match the plain form's."""
    from abcdbench.runner import run_specs
    full = run_specs('q', 'thinking', 'H1,H1+hyp,H3', 'rowcol', '0-3', 'r')
    split = (run_specs('q', 'thinking', 'H1,H3', 'rowcol', '0-2', 'r')
             + run_specs('q', 'thinking', 'H1+hyp,H1:3-3,H3:3-3', 'rowcol', '0-3', 'r'))
    key = lambda s: (s['hint'], s['arm'], s['run'])                         # noqa: E731
    assert len(full) == 12 and len(split) == 12
    assert sorted(map(key, split)) == sorted(map(key, full))
    assert {key(s): s for s in split} == {key(s): s for s in full}
    assert [s['run'] for s in split[6:]] == [0, 1, 2, 3, 3, 3]


def test_run_specs_take_one_run():
    """'--runs 0' is run 0 alone, the same spec as '0-0' (the 2026-12-21 smoke passed '0')."""
    from abcdbench.runner import run_specs
    one = run_specs('q', 'thinking', 'H1,H3:2', 'rowcol', '0', 'r')
    assert [(s['hint'], s['run']) for s in one] == [('H1', 0), ('H3', 2)]
    assert one[0] == run_specs('q', 'thinking', 'H1', 'rowcol', '0-0', 'r')[0]


def test_longer_sessions_are_stamped_and_logged(tmp_path):
    """--steps (longer sessions, 2026-12-18): '-steps<N>' in config_hash, a run_hash of its own,
    the intro and the header carry the session length, and every session plays N steps."""
    from types import SimpleNamespace
    from abcdbench.runner import overrides
    c = {**CFG, 'protocol': dict(CFG['protocol']), 'hash': 'h', 'models': {'mock': {}}}
    overrides(SimpleNamespace(model='mock', fmt='numbered', sessions=0, steps=30, thinking_cap=0,
                              uncapped=False, yarn=False, max_model_len=0, max_active=0,
                              yarn_factor=0), c)
    assert c['hash'] == 'h-steps30' and c['protocol']['n_steps'] == 30
    longer, _ = play(tmp_path / 'long', cfg=c)
    plain, _ = play(tmp_path / 'plain')
    assert longer.run_hash != plain.run_hash
    header = records(longer, 'header')[0]
    assert (header['n_sessions'], header['n_steps'], header['config_hash']) == (3, 30, 'h-steps30')
    assert records(plain, 'header')[0]['n_steps'] == 20
    assert 'Each session lasts 30 steps' in bytes(longer.context[1:]).decode()   # mock tokens = bytes
    steps = records(longer, 'step')
    assert [sum(r['session'] == k for r in steps) for k in (1, 2, 3)] == [30, 30, 30]
