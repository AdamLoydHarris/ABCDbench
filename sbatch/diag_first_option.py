# -*- coding: utf-8 -*-
"""
Created on Mon Oct 26 2026

@author: aharris

Diagnostic for the action-only readout (smoke v1-v3, 2026-10-26). On the first-step prompts of the
20 sessions of task-set run 0 (H1, numbered cells, action mode):
1. forced choice at the first answer token, with the instruction listing the moves in 4 rotated
   orders: does the preferred letter follow the first-listed option (a first-option bias)?
2. 'Answer:' written first, then a greedy scan of 8 tokens: does a letter come out at once?

    python sbatch/diag_first_option.py qwen3-8b
"""
# %%
import json
import sys

import numpy as np

from abcdbench import prompts
from abcdbench.backend import Template, four_way, hf_render, letter_ids
from abcdbench.config import load
from abcdbench.maze import ACTIONS

ORDERS = ['NESW', 'ESWN', 'SWNE', 'WNES']


def instruction(order):
    a, b, c, d = order
    return f"Reply with one letter: {a}, {b}, {c} or {d}."


def main(key):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    cfg = load()
    model = cfg['models'][key]
    tok = AutoTokenizer.from_pretrained(model['hf'], revision=model['revision'])
    encode = lambda text: tok.encode(text, add_special_tokens=False)          # noqa: E731
    kwargs = {'enable_thinking': False} if model['family'] == 'qwen3' else {}
    template = Template(hf_render(tok, **kwargs), encode, tok.decode)
    letters = letter_ids(encode)
    flat = sorted(i for v in letters.values() for i in v)
    llm = LLM(model=model['hf'], revision=model['revision'], max_model_len=8192,
              gpu_memory_utilization=0.85, enable_prefix_caching=True, max_logprobs=20, seed=0)

    contexts = []
    for k, task in enumerate(cfg['taskset']['runs'][0], start=1):
        text = (prompts.intro('H1', 'numbered') + '\n\n' +
                prompts.session_line(k, task['start'], 'numbered') + '\n')
        contexts.append(list(template.prefix) + encode(text))

    forced = {}
    for order in ORDERS:
        ps = [TokensPrompt(prompt_token_ids=template.ids(c, instruction(order))) for c in contexts]
        outs = llm.generate(ps, SamplingParams(max_tokens=1, temperature=0.0,
                                               logprob_token_ids=flat))
        rows = []
        for o in outs:
            lp = {i: x.logprob for i, x in o.outputs[0].logprobs[0].items()}
            probs, off = four_way(lp, letters)
            rows.append((probs, off))
        mean = {a: float(np.mean([p[a] for p, _ in rows])) for a in ACTIONS}
        top = [max(p, key=p.get) for p, _ in rows]
        forced[order] = {'mean_p': mean, 'off_letter': float(np.mean([o for _, o in rows])),
                         'top_is_first_listed': float(np.mean([t == order[0] for t in top]))}

    ps = [TokensPrompt(prompt_token_ids=template.ids(c, instruction('NESW')) + encode('Answer:'))
          for c in contexts]
    outs = llm.generate(ps, SamplingParams(max_tokens=8, temperature=0.0, logprob_token_ids=flat))
    cued = []
    for o in outs:
        out = o.outputs[0]
        pos = next((i for i, t in enumerate(out.token_ids) if t in flat), None)
        off = None
        if pos is not None:
            lp = {i: x.logprob for i, x in out.logprobs[pos].items()}
            off = four_way(lp, letters)[1]
        cued.append({'text': out.text, 'letter_pos': pos, 'off_letter_at_pos': off})

    print(json.dumps({'model': key, 'forced_first_token': forced,
                      'cued_answer': {
                          'letter_found': sum(c['letter_pos'] is not None for c in cued),
                          'n': len(cued),
                          'positions': [c['letter_pos'] for c in cued],
                          'texts': [c['text'] for c in cued[:8]]}}, indent=1))


if __name__ == '__main__':
    main(sys.argv[1])
