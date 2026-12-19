# -*- coding: utf-8 -*-
"""
@author: aharris

Real tokenizers, no GPU (abcdbench env, HF_HOME on /ceph): for every model whose tokenizer is
cached and every mode,
- prefix + segment-wise transcript + tail + suffix == the chat template applied to the whole message
- segment-wise tokenisation == natural tokenisation of the same text
- exactly one BOS, when the tokenizer has one
- each move letter has a single-token form
- the longest full run (H3 intro, 19 full reports, 20 sessions of 75 steps, and of 150 steps for
  longer sessions), the longest instruction or probe (with the restated cell when protocol.restate
  is set), the mode's generation cap and the backend's answer room fit under the window, per format
"""
import os

import numpy as np
import pytest

transformers = pytest.importorskip('transformers')

from abcdbench import prompts                                        # noqa: E402
from abcdbench.backend import Template, harmony_render, hf_render, letter_ids  # noqa: E402
from abcdbench.config import load                                    # noqa: E402
from abcdbench.formats import where                                  # noqa: E402
from abcdbench.loops import draw_run                                 # noqa: E402
from abcdbench.task import Session                                   # noqa: E402

CFG = load()


def tokenizer_or_skip(model):
    try:
        return transformers.AutoTokenizer.from_pretrained(model['hf'], local_files_only=True)
    except Exception:
        pytest.skip(f"tokenizer of {model['hf']} not cached")


def make_template(tok, model, mode):
    encode = lambda text: tok.encode(text, add_special_tokens=False)   # noqa: E731
    if model.get('harmony'):
        return Template(harmony_render(mode, '2026-10-26'), encode), encode
    kwargs = {'qwen3': {'enable_thinking': mode == 'thinking'},
              'llama3': {'date_string': CFG['generation']['date_string']}}.get(model['family'], {})
    return Template(hf_render(tok, **kwargs), encode), encode


def transcript(fmt, n_sessions, n_steps, seed=0, hint='H1'):
    """Segments of a plausible transcript: random moves, real rewards."""
    rng = np.random.default_rng(seed)
    segments = [prompts.intro(hint, fmt, n_steps, n_sessions) + '\n\n']
    for k, task in enumerate(draw_run(rng, n_sessions), start=1):
        env = Session(task['goals'], task['start'])
        segments.append(prompts.session_line(k, task['start'], fmt, n_sessions) + '\n')
        for t in range(1, n_steps + 1):
            action = 'NESW'[rng.integers(4)]
            node, reward = env.step(action)
            segments.append(prompts.step_line(t, action, reward, node, fmt) + '\n')
    return segments


@pytest.mark.parametrize('key', list(CFG['models']))
def test_template_split_and_tokenisation(key):
    model = CFG['models'][key]
    tok = tokenizer_or_skip(model)
    for mode in model['modes']:
        template, encode = make_template(tok, model, mode)
        segments = transcript('numbered', 2, 30)
        context = list(template.prefix) + [i for s in segments for i in encode(s)]
        render = (harmony_render(mode, '2026-10-26') if model.get('harmony') else
                  hf_render(tok, **({'enable_thinking': mode == 'thinking'}
                                    if model['family'] == 'qwen3' else
                                    {'date_string': CFG['generation']['date_string']}
                                    if model['family'] == 'llama3' else {})))
        # the plain tail, and tails with the current cell restated above them (protocol.restate)
        for tail in (prompts.instruction(mode), prompts.instruction(mode, where('numbered', 5)),
                     prompts.probe('predict', mode, where('numbered', 5))):
            ours = template.ids(context, tail)
            assert ours == render(''.join(segments) + tail), \
                f'{key}/{mode}: template split differs from a whole render'
            if tok.bos_token_id is not None and not model.get('harmony'):
                assert ours.count(tok.bos_token_id) == 1
        assert [i for s in segments for i in encode(s)] == encode(''.join(segments))
    letter_ids(encode)


# Known window overflows:
# - At the 8,192 thinking cap a full Qwen3 run exceeds 40,960 in row/column (44,354 needed with
#   the restated cell); the backend clips the cap late in such runs (window_clip), and latency is
#   also reported without sessions 19-20.
# - At the 2,048 CoT cap Gemma 3 1B's longest CoT run needs 33,673 of 32,768 in numbered (unused
#   once row/column was selected).
# At 150 steps per session (2026-12-18), a run is 66-73k tokens: Qwen3 (40,960) is over in every
# format and is left out of longer sessions; Gemma 3 1B (32,768) too.
OPEN = {('qwen3', 'rowcol'), ('gemma3', 'numbered')}
OPEN_150 = OPEN | {('qwen3', f) for f in ('grid', 'rowcol', 'numbered', 'natural')}


@pytest.mark.parametrize('n_steps', [75, 150])
@pytest.mark.parametrize('key', list(CFG['models']))
def test_a_full_run_fits(key, n_steps):
    """The longest run (H3 intro, 19 hypothesis lines with full 128-token reports, 20 sessions of
    n_steps) + the longest instruction or probe + the mode's generation cap (thinking cap, CoT
    cap, or the longest probe answer) + the answer room, under the model's window (native, or
    98,304 with YaRN in its yarn_formats), in every format and mode it may run. The backend cuts
    any cap that would overrun the window, so a failure here means caps cut late in runs, not a
    crash."""
    from abcdbench.backend import ANSWER_ROOM
    model = CFG['models'][key]
    tok = tokenizer_or_skip(model)
    p, g = CFG['protocol'], CFG['generation']
    over = []
    for fmt in model.get('formats', ['grid', 'rowcol', 'numbered', 'natural']):
        window = 98304 if fmt in model.get('yarn_formats', []) else model.get('window', 98304)
        lines = transcript(fmt, p['n_sessions'], n_steps, hint='H3')
        for mode in model['modes']:
            template, encode = make_template(tok, model, mode)
            n = len(template.prefix) + sum(len(encode(s)) for s in lines)
            reports = 19 * (len(encode(prompts.HYPOTHESIS.format(k=19, text='') + '\n')) +
                            g['report_cap'])
            cells = [where(fmt, n) for n in range(1, 10)] if p.get('restate') else [None]
            tails = [prompts.instruction(mode, c) for c in cells] + \
                [prompts.probe(k, mode, c) for k in prompts.PROBES for c in cells]
            tail = max(len(encode(t)) for t in tails) + len(template.suffix)
            cap = {'action': max(g['answer_cap'].values()),
                   'cot': g['cot_cap']}.get(mode, g['thinking_cap'])
            need = n + reports + tail + cap + ANSWER_ROOM
            if need > window:
                over.append((mode, fmt, need, window))
    unexpected = [o for o in over if (model['family'], o[1]) not in
                  (OPEN if n_steps == p['n_steps'] else OPEN_150)]
    assert not unexpected, (key, unexpected)
    if over:
        pytest.xfail(f'known overrun, clipped late by the backend (see OPEN): {over}')
