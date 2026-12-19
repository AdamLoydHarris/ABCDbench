# -*- coding: utf-8 -*-
"""
@author: aharris

The spatial test end to end on mocks: an oracle that reads the transcript back must score 1.0
on every form; the hash-random mock must not; a rerun skips trials already written.
"""
import asyncio
import json
import re

from abcdbench.backend import MockBackend, Reply
from abcdbench.maze import dist, move, toward
from abcdbench.spatial import PAIRS, run_spatial


class OracleMock(MockBackend):
    """Reads the numbered-format transcript (the mock's tokens are bytes) and moves optimally."""
    def text(self, ids):
        return bytes(ids[1:-1]).decode()

    def goal_now(self, text):
        listed = re.search(r'again and again: (.+?)\. Each visit', text)
        if listed:
            goals = [int(g) for g in re.findall(r'cell (\d)', listed[1])]
            return goals[text.count('reward +1') % 4]
        return int(re.search(r'Your goal is cell (\d)', text)[1])

    async def act(self, mode, ids, rng):
        text = self.text(ids)
        here = int(re.findall(r'(?:you are|now) at cell (\d)', text)[-1])
        return Reply(action=toward(here, self.goal_now(text))[0])

    async def ask(self, mode, ids, kind, rng):
        text = self.text(ids)
        here, goal = (int(x) for x in re.search(r'You are at cell (\d)\. Your goal is cell (\d)',
                                                text).groups())
        moves = []
        while here != goal:
            moves.append(toward(here, goal)[0])
            here = move(here, moves[-1])
        return Reply(text=' '.join(moves))


def load(out, form, mode='action'):
    return [json.loads(line) for line in open(out / f'mock__{mode}__numbered__{form}.jsonl')]


def test_oracle_scores_perfectly(tmp_path):
    n = asyncio.run(run_spatial(OracleMock(), 'mock', ['action'], ['numbered'],
                                ['open', 'closed', 'told'], tmp_path, repeats=1, n_loops=5))
    assert n == 72 + 72 + 5
    for form in ('open', 'closed'):
        records = load(tmp_path, form)
        assert len(records) == 72 and all(r['success'] for r in records)
    told = load(tmp_path, 'told')
    assert all(r['laps'] == 2 and all(r['legs_shortest']) and len(r['legs_shortest']) == 9
               for r in told)


def test_closed_loop_success_means_exact_shortest_steps(tmp_path):
    asyncio.run(run_spatial(OracleMock(), 'mock', ['action'], ['numbered'], ['closed'],
                            tmp_path, repeats=1))
    for r in load(tmp_path, 'closed'):
        start, goal = r['key'][4], r['key'][5]
        assert r['steps'] == dist(start, goal) == len(r['path']) - 1


def test_random_mock_is_imperfect_and_reruns_skip_written_trials(tmp_path):
    args = (['action'], ['numbered'], ['closed'], tmp_path)
    assert asyncio.run(run_spatial(MockBackend(), 'mock', *args, repeats=1)) == len(PAIRS)
    rate = sum(r['success'] for r in load(tmp_path, 'closed')) / len(PAIRS)
    assert rate < 0.9
    assert asyncio.run(run_spatial(MockBackend(), 'mock', *args, repeats=1)) == 0


def test_deep_context_check_puts_a_full_scripted_run_first(tmp_path):
    n = asyncio.run(run_spatial(OracleMock(), 'mock', ['action'], ['numbered'], ['deep'],
                                tmp_path, repeats=2))
    assert n == 72                                                 # one repeat, whatever `repeats`
    records = load(tmp_path, 'deep')
    assert all(r['success'] for r in records)
    assert min(r['depth'] for r in records) > 40000               # bytes here; ~60-75k real tokens


def test_records_carry_hashes_and_each_steps_readout(tmp_path):
    from abcdbench.prompts import PROMPT_HASH
    asyncio.run(run_spatial(MockBackend(), 'mock', ['action'], ['numbered'], ['closed'],
                            tmp_path, repeats=1, run_hash='abc'))
    for r in load(tmp_path, 'closed'):
        assert r['prompt_hash'] == PROMPT_HASH and r['run_hash'] == 'abc'
        assert len(r['reads']) == len(r['actions']) and all(x['probs'] for x in r['reads'])


def test_a_torn_line_is_redone_and_other_hashes_are_refused(tmp_path):
    import pytest
    args = (['action'], ['numbered'], ['closed'], tmp_path)
    asyncio.run(run_spatial(MockBackend(), 'mock', *args, repeats=1, run_hash='abc'))
    path = tmp_path / 'mock__action__numbered__closed.jsonl'
    lines = path.read_text().splitlines()
    path.write_text('\n'.join(lines[:-1]) + '\n' + lines[-1][:20])        # kill mid-write
    assert asyncio.run(run_spatial(MockBackend(), 'mock', *args, repeats=1,
                                   run_hash='abc')) == 1
    from abcdbench.spatial import read_written
    assert len(read_written(path, {})) == len(PAIRS)                     # the torn trial redone
    with pytest.raises(AssertionError, match='other prompts or settings'):
        asyncio.run(run_spatial(MockBackend(), 'mock', *args, repeats=1, run_hash='xyz'))


def test_the_default_prompts_are_unchanged_by_the_restate_variant():
    """Every v2 record carries prompt hash 22c70b48a637: the RESTATE variant must not move it."""
    from abcdbench import prompts
    assert prompts.PROMPT_HASH == '22c70b48a637' == prompts.prompt_hash()
    assert prompts.prompt_hash(restate=True) != prompts.PROMPT_HASH
    assert prompts.instruction('cot') == prompts.INSTRUCTIONS['cot']
    assert prompts.instruction('low', ' at cell 6.') == ('You are now at cell 6.\n'
                                                         'Reply with one letter: N, E, S or W.')


def test_restate_puts_the_current_cell_above_every_instruction(tmp_path):
    """RESTATE: each step's prompt ends with the agent's current cell, the same
    as the last position line of the transcript, then the instruction; records carry the
    variant's own prompt hash; the oracle still scores 1.0."""
    from abcdbench import prompts
    seen = []

    class Spy(OracleMock):
        async def act(self, mode, ids, rng):
            seen.append(self.text(ids))
            return await super().act(mode, ids, rng)

    for form in ('closed', 'deep'):
        asyncio.run(run_spatial(Spy(), 'mock', ['action'], ['numbered'], [form], tmp_path,
                                repeats=1, restate=True))
        records = load(tmp_path, form)
        assert all(r['success'] for r in records)
        assert {r['prompt_hash'] for r in records} == {prompts.RESTATE_HASH}
    for text in seen:
        head, restated = text.rsplit('You are now at cell ', 1)
        assert restated[2:].strip().startswith('Reply with one letter')
        assert re.findall(r'at cell (\d)', head)[-1] == restated[0]


def test_yarn_forms_run_their_base_form_once_and_are_keyed_apart(tmp_path):
    """--yarn: closed, deep and told served with YaRN are written as
    '<form>-yarn', one repeat of each pair, and scored by Stage 1 as their base form."""
    from abcdbench.analysis.stage1 import base, score
    n = asyncio.run(run_spatial(OracleMock(), 'mock', ['action'], ['numbered'],
                                ['closed-yarn', 'deep-yarn', 'told-yarn'], tmp_path, repeats=2,
                                n_loops=3))
    assert n == 72 + 72 + 3
    deep = load(tmp_path, 'deep-yarn')
    assert all(r['key'][3] == 'deep-yarn' and r['success'] for r in deep)
    assert min(r['depth'] for r in deep) > 40000                  # the scripted run comes first
    closed = load(tmp_path, 'closed-yarn')
    assert len(closed) == 72 and all(r['success'] and 'depth' not in r for r in closed)
    told = load(tmp_path, 'told-yarn')
    assert [base(f) for f in ('told-yarn', 'deep-yarn', 'closed')] == ['told', 'deep', 'closed']
    assert all(score(r, 'told-yarn') == 1.0 for r in told)


def test_a_deeper_deep_check_is_its_own_form(tmp_path):
    """deep150 (2026-12-18): the same check after 20 sessions x 150 steps, one repeat of each
    pair, written and keyed apart from deep, about twice as deep, and scored by Stage 1 as deep."""
    from abcdbench.analysis.stage1 import base
    from abcdbench.spatial import scripted_history
    n = asyncio.run(run_spatial(OracleMock(), 'mock', ['action'], ['numbered'],
                                ['deep', 'deep150'], tmp_path, repeats=2))
    assert n == 72 + 72
    deep, deeper = load(tmp_path, 'deep'), load(tmp_path, 'deep150')
    assert all(r['key'][3] == 'deep150' and r['success'] for r in deeper)
    assert 1.9 < min(r['depth'] for r in deeper) / max(r['depth'] for r in deep) < 2.1
    assert 'Each session lasts 150 steps' in scripted_history('numbered', n_steps=150)
    assert [base(f) for f in ('deep150', 'deep150-yarn', 'deep')] == ['deep', 'deep', 'deep']
