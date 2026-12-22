# -*- coding: utf-8 -*-
"""
@author: aharris

Model access: one interface (act, ask), a vLLM implementation and a deterministic mock for tests.

Prompts are token ids, never text: prefix + content + tail + suffix.
- prefix / suffix come from the model's own chat template, rendered twice with different contents
  and cut to the parts both renders share (`make_render`). gpt-oss renders through
  openai-harmony; Mistral Small 4 through mistral_common with the model card's SYSTEM_PROMPT.txt at
  a fixed date; DeepSeek V4, which ships no Jinja template, through a port of its own encoder for
  one user message (2026-12-21).
- content is tokenised segment by segment, each segment ENDING with its newline(s), so the ids of
  the history never change between steps and vLLM's prefix cache always hits. Separators go at
  the end because BPE pre-tokenisers merge punctuation with the newlines after it ('.\n\n' is one
  Qwen token); every boundary then falls before a letter. tests/test_templates.py checks that
  segment-wise ids equal natural tokenisation and a whole-message render, for every model.
- tail is the current instruction (or a probe) right after the last line, replaced every step.

Moves:
- action  : the reply opens with the answer cue 'Answer:'; the log-probabilities of N/E/S/W (and
            ' N' ...) are read with `logprob_token_ids` where the model writes its letter, and
            renormalised; the runner samples from them with its own RNG. Reading at the first reply
            token instead causes the choice to follow the listed order of the moves.
- cot     : thinking off; the model reasons in its reply and the final line is parsed strictly.
- thinking: phase 1 thinks until the end-of-thinking token or the cap (then the token is added);
            phase 2 writes the answer cue and reads the 4-way distribution as for action. Thinking
            never enters the history.

Every generation cap is cut to the room left in the model's window (`capped`): vLLM stops a
generation silently at the window but rejects a prompt that reaches it, so thinking that ran into
the window would make the answer request fail, and a requeued run would fail again at the same
step. A cut is logged as `window_clip` (tokens removed from the cap). Uncapped thinking
(`thinking_cap: None`, runner `--uncapped`) gets the whole room: a thought then
ends itself, or reaches the window and is `truncated`; no `window_clip` is written.
"""
# %%
import datetime
import hashlib
import json
from dataclasses import dataclass, field

import numpy as np

from abcdbench.formats import parse_action
from abcdbench.prompts import ANSWER_CUE, FORCE_ANSWER

LETTER_SCAN = 8                  # answer tokens scanned for the move letter
ANSWER_ROOM = 32                 # window tokens kept free after thinking or CoT for the answer
YARN_ORIGINAL = 32768            # Qwen3's native positions before YaRN (model card)
DATE = '2026-10-26'              # fixed date for renders that insert one (= generation.date_string)
EFFORTS = ('low', 'high', 'max')             # DeepSeek V4's reasoning efforts, each a thinking mode
THINK_END = {'gemma4': '<channel|>', 'mistral4': '[/THINK]', 'mistral5': '[/THINK]'}   # else '</think>'
AFTER_THINK = {'qwen3': '\n\n', 'qwen3.6': '\n\n'}   # what the template puts between thought and answer
from abcdbench.maze import ACTIONS


@dataclass
class Reply:
    text: str = ''                      # the answer (probes) or the visible reply (cot)
    action: str | None = None
    probs: dict | None = None           # N/E/S/W -> renormalised probability
    off_format: float | None = None     # probability mass on other tokens
    n_reasoning: int = 0                # thinking or visible-reasoning tokens
    truncated: bool = False             # thinking or reasoning hit its cap
    prompt_len: int = 0
    cached: int | None = None           # prompt tokens served from the prefix cache
    extra: dict = field(default_factory=dict)


# %% templates

def common_ends(a, b):
    """Longest shared prefix and suffix of two id lists."""
    i = 0
    while i < min(len(a), len(b)) and a[i] == b[i]:
        i += 1
    j = 0
    while j < min(len(a), len(b)) - i and a[-1 - j] == b[-1 - j]:
        j += 1
    return list(a[:i]), list(a[len(a) - j:])


class Template:
    """prefix + segment-wise content + tail + suffix, for one model and one mode."""
    def __init__(self, render, encode, decode=None):
        self.encode, self.decode = encode, decode
        self.prefix, self.suffix = common_ends(render('x'), render('y'))

    def clip(self, text, n):
        """text cut to its first n tokens"""
        ids = self.encode(text)
        return text if len(ids) <= n or self.decode is None else self.decode(ids[:n])

    def ids(self, context_ids, tail):
        """context_ids = prefix + segments so far (kept by the runner); tail = instruction or probe."""
        return context_ids + self.encode(tail) + self.suffix


def tokenizer_source(model):
    """Where a model's tokenizer loads from: the repo id, or a local folder (revision pinned by
    the download) for
    - a model whose root tokenizer needs remote code (Qwen4, 2026-12-22): its plain Hugging Face
      tokenizer in `tokenizer_subfolder` (e.g. tokenizer-compat/; transformers' subfolder= looks
      for a model config there and fails offline);
    - a Mistral-format-only repo (NemoChonk, family mistral5): the folder of its tekken.json."""
    import os
    from huggingface_hub import hf_hub_download
    sub = model.get('tokenizer_subfolder')
    if sub:
        name = f'{sub}/tokenizer_config.json'
    elif model['family'] == 'mistral5':
        name = 'tekken.json'
    else:
        return model['hf']
    return os.path.dirname(hf_hub_download(model['hf'], name, revision=model.get('revision')))


def load_tokenizer(model, **kw):
    source = tokenizer_source(model)
    if model['family'] == 'mistral5':     # no tokenizer_config.json: AutoTokenizer can't place it
        from transformers.tokenization_mistral_common import MistralCommonBackend
        return MistralCommonBackend.from_pretrained(source, **kw)
    from transformers import AutoTokenizer
    revision = model.get('revision') if source == model['hf'] else None
    return AutoTokenizer.from_pretrained(source, revision=revision, **kw)


def hf_render(tokenizer, **template_kwargs):
    def render(content):
        out = tokenizer.apply_chat_template([{'role': 'user', 'content': content}], tokenize=True,
                                            add_generation_prompt=True, **template_kwargs)
        return list(out['input_ids'] if hasattr(out, 'keys') else out)
    return render


def harmony_render(effort, date):
    from openai_harmony import (Conversation, HarmonyEncodingName, Message, ReasoningEffort,
                                Role, SystemContent, load_harmony_encoding)
    enc = load_harmony_encoding(HarmonyEncodingName.HARMONY_GPT_OSS)
    system = SystemContent.new().with_reasoning_effort(
        {'low': ReasoningEffort.LOW, 'high': ReasoningEffort.HIGH}[effort]
    ).with_conversation_start_date(date)

    def render(content):
        convo = Conversation.from_messages([Message.from_role_and_content(Role.SYSTEM, system),
                                            Message.from_role_and_content(Role.USER, content)])
        return list(enc.render_conversation_for_completion(convo, Role.ASSISTANT))
    return render


def mistral_system(model, date=DATE):
    """Mistral Small 4's system prompt: the model card's SYSTEM_PROMPT.txt (also the Jinja
    template's default system message) with today and yesterday fixed."""
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(model['hf'], 'SYSTEM_PROMPT.txt', revision=model.get('revision'))
    yesterday = (datetime.date.fromisoformat(date) - datetime.timedelta(days=1)).isoformat()
    with open(path) as f:
        return f.read().format(name=model['hf'].split('/')[-1], today=date, yesterday=yesterday)


def mistral_render(tokenizer, effort, system):
    """mistral_common's render (transformers' MistralCommonBackend), the path Mistral recommends.
    It matches the Jinja template with the same system message apart from the BOS (2026-12-21).
    system None: no system message (NemoChonk ships no system prompt)."""
    head = [] if system is None else [{'role': 'system', 'content': system}]

    def render(content):
        out = tokenizer.apply_chat_template(
            head + [{'role': 'user', 'content': content}],
            tokenize=True, add_generation_prompt=True, reasoning_effort=effort)
        return list(out['input_ids'] if hasattr(out, 'keys') else out)
    return render


# DeepSeek V4 (deepseek-ai/DeepSeek-V4-Flash-0731 @ 7872f01b, encoding/encoding_dsv4.py, MIT): one
# user message in thinking mode is BOS + the effort's preamble + <｜User｜>content<｜Assistant｜><think>;
# the reply is thought + </think> + answer. Preambles copied verbatim (REASONING_EFFORT_PROMPTS).
DS_BOS, DS_USER, DS_ASSISTANT = '<｜begin▁of▁sentence｜>', '<｜User｜>', '<｜Assistant｜>'
DS_EFFORT = {
    'low': '',
    'high': (
        "Reasoning Effort: Absolute maximum with no shortcuts permitted.\n"
        "You MUST be very thorough in your thinking and comprehensively decompose the problem to resolve the root cause, rigorously stress-testing your logic against all potential paths, edge cases, and adversarial scenarios.\n"
        "Explicitly write out your entire deliberation process, documenting every intermediate step, considered alternative, and rejected hypothesis to ensure absolutely no assumption is left unchecked.\n\n"
    ),
    'max': (
        "Reasoning Effort: Beyond maximum — exhaustive, relentless, and uncompromising.\n"
        "You MUST reason with the utmost depth and rigor, leaving absolutely nothing to chance: exhaustively decompose the problem into its most fundamental components, trace every causal chain to its root, and resolve the underlying cause rather than any surface symptom.\n"
        "Do not stop reasoning until you have independently verified the solution from multiple angles and are certain that no assumption remains unchecked and no error remains undiscovered.\n\n"
    ),
}


def deepseek_render(tokenizer, effort):
    def render(content):
        text = DS_BOS + DS_EFFORT[effort] + DS_USER + content + DS_ASSISTANT + '<think>'
        return list(tokenizer.encode(text, add_special_tokens=False))
    return render


def make_render(tokenizer, model, mode, gen):
    """The render of one user message for `model` in `mode`: the source of its Template."""
    family = model['family']
    if model.get('harmony'):
        return harmony_render(mode, DATE)
    if family in ('qwen3', 'qwen3.6', 'qwen4', 'gemma4'):
        return hf_render(tokenizer, enable_thinking=(mode == 'thinking'))
    if family == 'llama3':
        return hf_render(tokenizer, date_string=gen['date_string'])
    if family == 'mistral4':
        return mistral_render(tokenizer, 'high' if mode == 'thinking' else 'none',
                              mistral_system(model))
    if family == 'mistral5':      # NemoChonk: efforts low/high/max, card default high; no system prompt
        assert mode == 'thinking', f'NemoChonk runs thinking only, not {mode}'
        return mistral_render(tokenizer, 'high', None)
    if family == 'deepseek4':
        assert mode in EFFORTS, f'DeepSeek V4 runs a reasoning effort {EFFORTS}, not {mode}'
        return deepseek_render(tokenizer, mode)
    return hf_render(tokenizer)


def mode_thinks(model, mode):
    """Does `mode` think first? gpt-oss always does; DeepSeek V4's modes are its efforts."""
    return (mode == 'thinking' or model.get('harmony', False) or
            (model['family'] == 'deepseek4' and mode in EFFORTS))


def think_markers(tokenizer, model, encode):
    """(stop ids for phase 1, ids that close thinking and open the answer)"""
    if model.get('harmony'):
        stop = [tokenizer.convert_tokens_to_ids(t) for t in ('<|end|>', '<|return|>')]
        return stop, encode('<|end|><|start|>assistant<|channel|>final<|message|>')
    end = tokenizer.convert_tokens_to_ids(THINK_END.get(model['family'], '</think>'))
    after = AFTER_THINK.get(model['family'], '')
    return [end], [end] + (encode(after) if after else [])


def letter_ids(encode):
    """Token ids of each move letter, with and without a leading space (single tokens only)."""
    out = {}
    for a in ACTIONS:
        ids = [encode(v) for v in (a, ' ' + a)]
        out[a] = sorted({i[0] for i in ids if len(i) == 1})
        assert out[a], f'no single-token form of {a}'
    return out


def four_way(logprobs, ids_by_letter):
    """Renormalised N/E/S/W probabilities and the off-format mass from raw log-probabilities."""
    mass = {a: sum(np.exp(logprobs[i]) for i in ids if i in logprobs)
            for a, ids in ids_by_letter.items()}
    total = sum(mass.values())
    return {a: m / total for a, m in mass.items()}, 1.0 - total


def sample(probs, rng):
    return ACTIONS[rng.choice(len(ACTIONS), p=[probs[a] for a in ACTIONS])]


# %% mock

class MockBackend:
    """Deterministic stand-in: replies depend only on the prompt ids. Tokens are bytes."""
    name = 'mock'

    def __init__(self):
        self.calls = []                                   # (kind, prompt ids) for the tests

    def template(self, mode):
        encode = lambda text: list(text.encode())         # noqa: E731
        decode = lambda ids: bytes(ids).decode(errors='ignore')   # noqa: E731
        return Template(lambda c: [1] + encode(c) + [2], encode, decode)

    def _digest(self, ids):
        return int(hashlib.sha256(np.asarray(ids, dtype=np.int64).tobytes()).hexdigest(), 16)

    async def act(self, mode, ids, rng):
        self.calls.append(('act', list(ids)))
        h = self._digest(ids)
        probs = {a: 0.1 for a in ACTIONS}
        probs[ACTIONS[h % 4]] = 0.7
        return Reply(action=sample(probs, rng), probs=probs, off_format=0.0, prompt_len=len(ids))

    async def ask(self, mode, ids, kind, rng):
        self.calls.append((kind, list(ids)))
        return Reply(text=f'cell {1 + self._digest(ids) % 9}', prompt_len=len(ids))

    async def complete(self, mode, ids, cap, rng):
        """A judge verdict whose 'cycles' claim follows the prompt's digest."""
        self.calls.append(('complete', list(ids)))
        claims = dict.fromkeys(('fixed_set', 'fixed_order', 'four', 'changes', 'no_hypothesis'),
                               False)
        return Reply(text=json.dumps({**claims, 'cycles': self._digest(ids) % 2 == 0,
                                      'label': 'mock'}), prompt_len=len(ids))


# %% vLLM

class VllmBackend:
    """
    One AsyncLLM engine for one model. Runs share it as concurrent asyncio tasks; continuous
    batching and the prefix cache do the rest.
    """
    def __init__(self, model, config, seed=0, yarn=False):
        """yarn: switch the model's rope to YaRN (Qwen3, only in its yarn_formats)."""
        from vllm import AsyncEngineArgs
        from vllm.v1.engine.async_llm import AsyncLLM

        self.model, self.gen = model, config['generation']
        self.name = model['key']
        self.tokenizer = load_tokenizer(model)
        yarn = yarn and bool(model.get('yarn_factor'))
        window = model.get('max_model_len') or (98304 if yarn else model.get('window', 98304))
        args = dict(model=model['hf'], revision=model.get('revision'), seed=seed,
                    tensor_parallel_size=model['gpus'], enable_prefix_caching=True,
                    gpu_memory_utilization=config['serving']['gpu_memory_utilization'],
                    max_model_len=window, max_logprobs=20)
        self.yarn, self.window = yarn, window
        if yarn:
            # transformers 5 keeps rope_theta inside rope_parameters: copy, then switch to YaRN
            from transformers import AutoConfig
            rope = dict(AutoConfig.from_pretrained(model['hf'], revision=model.get('revision'))
                        .rope_parameters)
            rope.update(rope_type='yarn', factor=model['yarn_factor'],
                        original_max_position_embeddings=YARN_ORIGINAL)
            # vLLM 0.32 takes a YaRN model's max_position_embeddings as already scaled (it no
            # longer multiplies by `factor`), so without this it refuses any window over 40,960.
            # The rotary embedding itself reads only `factor` and original_max_position_embeddings,
            # so this sets the allowed length, not the rope.
            args['hf_overrides'] = {'rope_parameters': rope, 'max_position_embeddings':
                                    int(YARN_ORIGINAL * model['yarn_factor'])}
        if model['family'] == 'gemma3':
            args['limit_mm_per_prompt'] = {'image': 0}
        if model.get('tokenizer_subfolder'):   # prompts are token ids; vLLM detokenizes with it
            args['tokenizer'] = tokenizer_source(model)
        args.update(model.get('engine_args', {}))   # e.g. language_model_only, the card's KV dtype
        self.engine = AsyncLLM.from_engine_args(AsyncEngineArgs(**args))
        self.encode = lambda text: self.tokenizer.encode(text, add_special_tokens=False)  # noqa
        self.letters = letter_ids(self.encode)
        self._templates, self._n = {}, 0

    # -- templates and thinking markers

    def template(self, mode):
        if mode not in self._templates:
            render = make_render(self.tokenizer, self.model, mode, self.gen)
            self._templates[mode] = Template(render, self.encode, self.tokenizer.decode)
        return self._templates[mode]

    def thinks(self, mode):
        return mode_thinks(self.model, mode)

    def think_markers(self):
        """(stop ids for phase 1, ids that close thinking and open the answer)"""
        return think_markers(self.tokenizer, self.model, self.encode)

    # -- generation

    def params(self, mode, rng, **kw):
        from vllm import SamplingParams
        style = 'thinking' if self.thinks(mode) else 'plain'
        sampling = self.model['sampling'].get(style) or self.model['sampling']['plain']
        return SamplingParams(seed=int(rng.integers(2 ** 31)), **sampling, **kw)

    async def generate(self, ids, params):
        from vllm.inputs import TokensPrompt
        self._n += 1
        final = None
        async for out in self.engine.generate(TokensPrompt(prompt_token_ids=list(ids)), params,
                                              request_id=f'{self.name}-{self._n}'):
            final = out
        return final

    def capped(self, reply, cap, ids, keep=0):
        """`cap`, cut to the room left in the window after `ids` with `keep` tokens to spare.
        No cap (None: uncapped thinking) is the room itself, and nothing is clipped."""
        room = max(1, self.window - len(ids) - keep)
        if cap is None:
            return room
        if room < cap:
            reply.extra['window_clip'] = max(reply.extra.get('window_clip', 0), cap - room)
        return min(cap, room)

    async def think(self, mode, ids, rng, reply, keep=ANSWER_ROOM):
        """Phase 1: think until the end-of-thinking token or the cap. Fills the reasoning fields
        of `reply` and returns the ids up to the answer position."""
        stop, close = self.think_markers()
        cap = self.capped(reply, self.gen['thinking_cap'], ids, keep)
        out = await self.generate(ids, self.params(mode, rng, max_tokens=cap, stop_token_ids=stop))
        thought = list(out.outputs[0].token_ids)
        reply.extra['thought'] = out.outputs[0].text     # logged for analysis, never in the transcript
        reply.cached = out.num_cached_tokens
        reply.truncated = not (thought and thought[-1] in stop)
        if self.model.get('harmony') and not reply.truncated and thought[-1] != stop[0]:
            # gpt-oss skipped to its final channel and answered: answer at its own header
            header = self.encode('<|channel|>final<|message|>')
            for k in range(len(thought) - len(header), -1, -1):
                if thought[k:k + len(header)] == header:
                    reply.n_reasoning = k
                    return list(ids) + thought[:k + len(header)]
        if thought and thought[-1] in stop:
            thought = thought[:-1]
        reply.n_reasoning = len(thought)
        return list(ids) + thought + close

    async def read_letters(self, ids):
        """
        Let the model write its answer in its own format (greedy, up to LETTER_SCAN tokens) and
        read the 4-way distribution at the first position where it writes a move letter.
        Reading at a fixed position fails because Qwen3 opens with '**' or 'Answer', putting
        33-100% of the mass off the letters, and 'N' doubles as the start of 'No', 'Now', 'Next'.
        Returns (probs, off_format, letter position, text, cached); probs is None when no letter
        appears.
        """
        from vllm import SamplingParams
        flat = sorted(i for v in self.letters.values() for i in v)
        out = await self.generate(ids, SamplingParams(max_tokens=LETTER_SCAN, temperature=0.0,
                                                      logprob_token_ids=flat))
        o = out.outputs[0]
        for pos, token in enumerate(o.token_ids):
            if token in flat:
                lp = {i: x.logprob for i, x in o.logprobs[pos].items()}
                probs, off = four_way(lp, self.letters)
                return probs, off, pos, o.text, out.num_cached_tokens
        return None, 1.0, None, o.text, out.num_cached_tokens

    async def answer(self, reply, ids, rng):
        """Fill the move of `reply` from the letter read at `ids` (the answer position)."""
        probs, off, pos, text, cached = await self.read_letters(ids)
        reply.probs, reply.off_format = probs, off
        reply.extra.update(answer_text=text, letter_pos=pos)
        reply.cached = reply.cached if reply.cached is not None else cached
        reply.action = sample(probs, rng) if probs is not None else parse_action(text)
        return reply

    async def act(self, mode, ids, rng):
        reply = Reply(prompt_len=len(ids))
        if mode == 'cot':
            cap = self.capped(reply, self.gen['cot_cap'], ids, ANSWER_ROOM)
            out = await self.generate(ids, self.params(mode, rng, max_tokens=cap))
            o = out.outputs[0]
            reply.text, reply.n_reasoning = o.text, len(o.token_ids)
            reply.truncated, reply.cached = o.finish_reason == 'length', out.num_cached_tokens
            if reply.truncated:
                # cut at the cap, like thinking: close with the answer cue and read the letter.
                # The cut text is not parsed because its last line is mid-reasoning ('Move 18: N').
                closed = list(ids) + list(o.token_ids) + self.encode(FORCE_ANSWER)
                return await self.answer(reply, closed, rng)
            reply.action = parse_action(o.text)
            return reply
        if self.thinks(mode):
            # after thinking (closed by the model or at the cap) the answer opens with the cue,
            # otherwise Qwen3 carries its reasoning on into the answer when cut at the cap
            ids = await self.think(mode, ids, rng, reply)
        # action-only too: without the cue Qwen3 opens with prose, and a letter forced at the
        # first token follows the listed order
        return await self.answer(reply, list(ids) + self.encode(ANSWER_CUE), rng)

    async def ask(self, mode, ids, kind, rng):
        """A free-text answer. `extra['answer_cut']`: the answer itself reached its cap (the
        answer cap, or the CoT cap in CoT); a cut answer is not parsed (spatial, runner)."""
        reply = Reply(prompt_len=len(ids))
        cap = self.gen['answer_cap'][kind]
        if self.thinks(mode):
            ids = await self.think(mode, ids, rng, reply, keep=cap)
        elif mode == 'cot':
            cap = self.gen['cot_cap']
        elif kind in self.gen.get('cued_asks', []):
            # action-only: the answer opens with the cue, as action-only moves do
            ids = list(ids) + self.encode(ANSWER_CUE)
            reply.extra['cued'] = True
        cap = self.capped(reply, cap, ids)
        out = await self.generate(ids, self.params(mode, rng, max_tokens=cap))
        o = out.outputs[0]
        reply.text = o.text
        reply.extra['answer_cut'] = o.finish_reason == 'length'
        if mode == 'cot':                     # the reasoning is the reply itself
            reply.n_reasoning, reply.truncated = len(o.token_ids), o.finish_reason == 'length'
        reply.cached = reply.cached if reply.cached is not None else out.num_cached_tokens
        return reply

    async def complete(self, mode, ids, cap, rng):
        """A greedy reply of up to `cap` tokens (the judge), after thinking if the mode thinks."""
        from vllm import SamplingParams
        reply = Reply(prompt_len=len(ids))
        if self.thinks(mode):
            ids = await self.think(mode, ids, rng, reply, keep=cap)
        cap = self.capped(reply, cap, ids)
        out = await self.generate(ids, SamplingParams(temperature=0.0, max_tokens=cap))
        reply.text = out.outputs[0].text
        reply.truncated = reply.truncated or out.outputs[0].finish_reason == 'length'
        reply.cached = reply.cached if reply.cached is not None else out.num_cached_tokens
        return reply

    def kv_capacity_tokens(self):
        """KV capacity in tokens, or None if the frontend was not told (then the caller caps)."""
        cache = self.engine.vllm_config.cache_config
        return cache.num_gpu_blocks * cache.block_size if cache.num_gpu_blocks else None

    def shutdown(self):
        self.engine.shutdown()
