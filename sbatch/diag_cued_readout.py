# -*- coding: utf-8 -*-
"""
Created on Mon Oct 26 2026

@author: aharris

Diagnostic 2 for the action-only readout, after diag_first_option.py (job 3833626) showed that the
forced first token follows the listed order. Is the move read after a written 'Answer:' cue a
real choice, or another artefact?
1. Order: the first-step prompts of task-set run 0 (H1, numbered cells), with the move list in
   4 rotated orders. A real choice keeps its top letter when the list is rotated.
2. Validity: the first step of the spatial closed-loop test (goal shown), all 72 start-goal
   pairs, in all 4 formats and 4 orders. A real choice puts its mass on moves that shorten the
   distance to the goal; a uniform guess puts 0.375 there on average.
Both readouts run on the same prompts: the forced first token, and the cued scan (8 greedy tokens,
the 4-way distribution read at the first move letter, as backend.read_letters does).

    python sbatch/diag_cued_readout.py qwen3-8b
"""
# %%
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from abcdbench import prompts
from abcdbench.backend import LETTER_SCAN, Template, four_way, hf_render, letter_ids
from abcdbench.config import load
from abcdbench.formats import FORMATS, name, where
from abcdbench.maze import ACTIONS, dist, move
from abcdbench.spatial import PAIRS

ORDERS = ['NESW', 'ESWN', 'SWNE', 'WNES']
READOUTS = ('forced', 'cued')
OUT = Path('data/diag')


def instruction(order):
    a, b, c, d = order
    return f"Reply with one letter: {a}, {b}, {c} or {d}."


def shortening(start, goal):
    """moves that bring the goal one step closer"""
    return [a for a in ACTIONS if dist(move(start, a), goal) < dist(start, goal)]


def items(cfg):
    """(description, first-step context text) for the order test and the spatial test"""
    out = []
    for k, task in enumerate(cfg['taskset']['runs'][0], start=1):
        text = (prompts.intro('H1', 'numbered') + '\n\n' +
                prompts.session_line(k, task['start'], 'numbered') + '\n')
        out.append(({'test': 'order', 'item': k}, text))
    for fmt in FORMATS:
        for start, goal in PAIRS:
            intro = (prompts.spatial_intro(fmt) + '\n\n' +
                     prompts.SPATIAL['closed'].format(goal=name(fmt, goal)))
            text = (intro + '\n\n' +
                    prompts.SPATIAL['start'].format(where=where(fmt, start, goal)) + '\n')
            out.append(({'test': 'spatial', 'fmt': fmt, 'item': (start, goal),
                         'good': shortening(start, goal)}, text))
    return out


def top(probs):
    return max(probs, key=probs.get)


def summarise(rows, readout):
    """one row of the summary table for a set of records and one readout"""
    found = [r for r in rows if r[readout] is not None]
    tops = {}
    for r in found:
        tops.setdefault(r['item'], set()).add(top(r[readout]))
    out = {'n': len(rows), 'letter_found': len(found),
           'off_letter': float(np.mean([r[readout + '_off'] for r in found])) if found else None,
           'top_is_first_listed': float(np.mean([top(r[readout]) == r['order'][0]
                                                 for r in found])) if found else None,
           'same_top_all_orders': float(np.mean([len(v) == 1 for v in tops.values()]))
           if tops else None,
           'tops': dict(Counter(top(r[readout]) for r in found))}
    if rows[0]['test'] == 'spatial':
        out['p_shortening'] = float(np.mean([sum(r[readout][a] for a in r['good'])
                                             for r in found])) if found else None
        out['top_shortening'] = float(np.mean([top(r[readout]) in r['good']
                                               for r in found])) if found else None
        out['chance'] = float(np.mean([len(r['good']) / 4 for r in rows]))
    return out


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
    params = {'forced': SamplingParams(max_tokens=1, temperature=0.0, logprob_token_ids=flat),
              'cued': SamplingParams(max_tokens=LETTER_SCAN, temperature=0.0,
                                     logprob_token_ids=flat)}
    cue = encode(prompts.ANSWER_CUE)

    rows = []
    for order in ORDERS:
        batch = items(cfg)
        ids = [template.ids(list(template.prefix) + encode(text), instruction(order))
               for _, text in batch]
        outs = {'forced': llm.generate([TokensPrompt(prompt_token_ids=i) for i in ids],
                                       params['forced']),
                'cued': llm.generate([TokensPrompt(prompt_token_ids=i + cue) for i in ids],
                                     params['cued'])}
        for n, (item, _) in enumerate(batch):
            row = {**item, 'order': order}
            for readout in READOUTS:
                o = outs[readout][n].outputs[0]
                pos = next((p for p, t in enumerate(o.token_ids) if t in flat), None)
                probs, off = None, None
                if pos is not None:
                    probs, off = four_way({i: x.logprob for i, x in o.logprobs[pos].items()},
                                          letters)
                row.update({readout: probs, readout + '_off': off, readout + '_pos': pos,
                            readout + '_text': o.text})
            rows.append(row)

    summary = {'model': key, 'prompt_hash': prompts.PROMPT_HASH}
    for readout in READOUTS:
        summary[f'order/{readout}'] = summarise([r for r in rows if r['test'] == 'order'],
                                                readout)
        for fmt in FORMATS:
            summary[f'spatial/{fmt}/{readout}'] = summarise(
                [r for r in rows if r['test'] == 'spatial' and r['fmt'] == fmt], readout)

    OUT.mkdir(parents=True, exist_ok=True)
    k = 1
    while (OUT / f'cued_readout_{key}_{k}.json').exists():                # never overwrite
        k += 1
    (OUT / f'cued_readout_{key}_{k}.json').write_text(json.dumps(
        {'summary': summary, 'rows': rows}, default=list))
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main(sys.argv[1])
