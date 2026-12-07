# -*- coding: utf-8 -*-
"""
Created on Wed Oct 28 2026

@author: aharris

The answer rules of config v2 and parser v2 (decisions 2026-10-27), on a VllmBackend whose engine
is faked: a CoT move cut at its cap is read after the forced cue, never from its cut text; an
action-only route opens with the answer cue; an answer cut at its cap is flagged and parses to
nothing, in the spatial test and in the runner's probes.
"""
import asyncio
from types import SimpleNamespace

import numpy as np

from abcdbench.backend import MockBackend, Reply, VllmBackend, letter_ids
from abcdbench.prompts import ANSWER_CUE, FORCE_ANSWER
from abcdbench.spatial import open_loop

from test_runner import play, records

GEN = {'cot_cap': 2048, 'thinking_cap': 8192, 'cued_asks': ['route'],
       'answer_cap': {'predict': 64, 'recall': 64, 'rule': 128, 'route': 64}}


class FakeEngine(VllmBackend):
    """VllmBackend without vLLM: `generate` replays scripted outputs and logs the prompts; the
    letter read after a cue always finds E."""
    def __init__(self, *outputs):
        self.model, self.gen, self.name, self.window = {'key': 'fake'}, GEN, 'fake', 40960
        self.encode = lambda text: list(text.encode())                   # noqa: E731
        self.letters = letter_ids(self.encode)
        self.outputs, self.prompts, self.read_at = list(outputs), [], None

    def thinks(self, mode):
        return False

    def params(self, mode, rng, **kw):
        return kw

    async def generate(self, ids, params):
        self.prompts.append(list(ids))
        text, finish = self.outputs.pop(0)
        out = SimpleNamespace(text=text, token_ids=list(text.encode()), finish_reason=finish)
        return SimpleNamespace(outputs=[out], num_cached_tokens=0)

    async def read_letters(self, ids):
        self.read_at = list(ids)
        return {'N': 0.0, 'E': 1.0, 'S': 0.0, 'W': 0.0}, 0.0, 0, 'E', 0


RNG = lambda: np.random.default_rng(0)                                   # noqa: E731


def test_a_cut_cot_move_is_read_after_the_forced_cue():
    text = 'Plan:\nMove 18: N'                          # parses as N, but it is mid-reasoning
    cut = FakeEngine((text, 'length'))
    reply = asyncio.run(cut.act('cot', [7, 7], RNG()))
    assert reply.action == 'E' and reply.truncated
    assert cut.read_at == [7, 7] + list(text.encode()) + list(FORCE_ANSWER.encode())
    whole = FakeEngine((text, 'stop'))
    reply = asyncio.run(whole.act('cot', [7, 7], RNG()))
    assert reply.action == 'N' and whole.read_at is None


def test_action_only_routes_open_with_the_cue_and_cuts_are_flagged():
    backend = FakeEngine((' N E', 'stop'), ('cell 3', 'stop'), ('To solve this maze, we', 'length'))
    route = asyncio.run(backend.ask('action', [5], 'route', RNG()))
    assert backend.prompts[0] == [5] + list(ANSWER_CUE.encode())
    assert route.extra == {'cued': True, 'answer_cut': False} and route.text == ' N E'
    asyncio.run(backend.ask('action', [5], 'predict', RNG()))
    assert backend.prompts[1] == [5]                                      # probes are not cued
    cut = asyncio.run(backend.ask('action', [5], 'route', RNG()))
    assert cut.extra['answer_cut']


def test_a_cut_route_is_no_route():
    class Cut(MockBackend):
        async def ask(self, mode, ids, kind, rng):
            return Reply(text='E', extra={'answer_cut': True})
    record = asyncio.run(open_loop(Cut(), 'action', 'numbered', 5, 6, ('mock', 'action',
                                                                         'numbered', 'open', 5, 6, 0)))
    assert record['moves'] is None and not record['success'] and record['answer_cut']


def test_a_cut_probe_answer_names_no_cell(tmp_path):
    class Cut(MockBackend):
        async def ask(self, mode, ids, kind, rng):
            reply = await super().ask(mode, ids, kind, rng)
            reply.extra['answer_cut'] = kind == 'recall'
            return reply
    run, _ = play(tmp_path, backend=Cut())
    recall = [p for p in records(run, 'probe') if p['kind'] == 'recall']
    predict = [p for p in records(run, 'probe') if p['kind'] == 'predict']
    assert len(recall) == 3 and all(p['cell'] is None and p['answer_cut'] for p in recall)
    assert predict and all(p['cell'] is not None for p in predict)


class Thinker(FakeEngine):
    """Phase 1 of thinking on the fake engine: stop id 0 ends a thought, 9 closes it."""
    def __init__(self, cap, *outputs):
        super().__init__(*outputs)
        self.gen, self.seen = {**GEN, 'thinking_cap': cap}, []

    def think_markers(self):
        return [0], [9]

    def params(self, mode, rng, **kw):
        self.seen.append(kw)
        return kw


def test_uncapped_thinking_gets_the_room_and_is_cut_only_at_the_window():
    """thinking_cap None (decision 2026-11-09): the thought may fill the room left in the
    window; it is truncated only if it reaches it, and no window_clip is written. A cap keeps
    its old rule: cut to the room, and the cut logged."""
    ids = [7] * 100
    free = Thinker(None, ('thought\x00', 'stop'), ('long', 'length'))
    reply = Reply(prompt_len=100)
    out = asyncio.run(free.think('thinking', ids, RNG(), reply, keep=64))
    assert free.seen[0]['max_tokens'] == 40960 - 100 - 64
    assert not reply.truncated and reply.n_reasoning == 7 and 'window_clip' not in reply.extra
    assert out == ids + list(b'thought') + [9]
    reply = Reply(prompt_len=100)
    asyncio.run(free.think('thinking', ids, RNG(), reply, keep=64))
    assert reply.truncated and 'window_clip' not in reply.extra
    capped = Thinker(40900, ('x\x00', 'stop'))                # room is 40,796
    reply = Reply(prompt_len=100)
    asyncio.run(capped.think('thinking', ids, RNG(), reply, keep=64))
    assert capped.seen[0]['max_tokens'] == 40960 - 164
    assert reply.extra['window_clip'] == 40900 - (40960 - 164)
