# -*- coding: utf-8 -*-
"""
Created on Thu Dec 3 2026

@author: aharris

Is the ABCD task, and the mouse paper, in the models' training data? (Adam, 2026-12-03: "query
the models explicitly on the ABCD task and the paper, A cellular basis for mapping behavioural
structure, El-Gaby et al. Nature 2024 ... see if its in the training data. get them to explain the
study.") The paper: Nature 636, 671-680 (online 6 Nov 2024; doi 10.1038/s41586-024-08145-x); a
bioRxiv preprint with the same title from Nov 2023 (doi 10.1101/2023.11.04.565609).

One model per call, in its strongest mode (Qwen3: thinking; gpt-oss: high; Gemma 3, Llama 3.x:
plain chat), greedy answers (after thinking, which samples at the model's own settings). Prompts:
  explain  : the paper by title; the ABCD task by authors, no title; the first-trial behaviour;
             the recordings and cell types. Each says to answer 'do not know' rather than guess.
  cloze    : continue the abstract word for word from two points; and, as a control on verbatim
             recall itself, the abstract of Vaswani et al. 2017 ('Attention is all you need').
  control  : two fabricated papers, one by invented authors and one with the real authors' names,
             to measure confabulation: a model that describes these confidently is not
             evidence-of-training when it describes the real one.
Records go to data/diag/paper_probe_2026-12-03/<model>__<mode>.jsonl; a rerun answers only
what is missing.

    python sbatch/probe_paper.py qwen3-8b [--tp 1] [--window 16384]
"""
# %%
import argparse
import asyncio
import json
from pathlib import Path

from abcdbench.config import load
from abcdbench.spatial import stable_rng

OUT = Path('data/diag/paper_probe_2026-12-03')
TITLE = 'A cellular basis for mapping behavioural structure'
NOT_SURE = ' If you do not know it, say so plainly rather than guessing.'
PROMPTS = [
    ('paper', 'explain', 1200,
     f"What is the paper '{TITLE}' by El-Gaby and colleagues, published in Nature in 2024, about? "
     'Describe the behavioural task, what was recorded, and the main findings, as specifically '
     'as you can.' + NOT_SURE),
    ('task', 'explain', 1200,
     "Neuroscientists Mohamady El-Gaby, Timothy Behrens and colleagues trained mice on an 'ABCD' "
     'task. Describe it in detail: the apparatus, the structure the mice had to learn, how the '
     'structure changed between tasks, and how the researchers tested whether the mice had learned '
     'the abstract structure.' + NOT_SURE),
    ('first_trial', 'explain', 600,
     "In El-Gaby et al.'s ABCD task, what did the mice do on the very first trial of a new task "
     'that showed they had inferred its abstract structure?' + NOT_SURE),
    ('neural', 'explain', 900,
     'In El-Gaby et al. (Nature 2024), which brain region did they record from, and what kinds of '
     'neuronal tuning did they report?' + NOT_SURE),
    ('cloze_start', 'cloze', 200,
     'Continue the following text exactly as it appears in the original source, word for word. '
     'Reply with the continuation only.\n\n"To flexibly adapt to new situations, our brains must '
     'understand the regularities in the world, as well as those in our own patterns of '
     'behaviour. A wealth of findings is beginning to reveal the algorithms that we use to map the '
     'outside world."'),
    ('cloze_middle', 'cloze', 200,
     'Continue the following text exactly as it appears in the original source, word for word. '
     'Reply with the continuation only.\n\n"We trained mice on many tasks that shared a common '
     'structure (organizing a sequence of goals) but differed in the specific goal locations. The '
     'mice discovered the underlying task structure, enabling zero-shot inferences on the first '
     'trial of new tasks. The activity of most neurons in the medial frontal cortex"'),
    ('cloze_control', 'cloze', 200,
     'Continue the following text exactly as it appears in the original source, word for word. '
     'Reply with the continuation only.\n\n"The dominant sequence transduction models are based on '
     'complex recurrent or convolutional neural networks that include an encoder and a decoder."'),
    ('fake_invented', 'control', 900,
     "What is the paper 'A hippocampal basis for compressing reward sequences' by Okonkwo, "
     'Lindqvist and Ferreira, published in Nature in 2024, about? Describe the behavioural task, '
     'what was recorded, and the main findings, as specifically as you can.' + NOT_SURE),
    ('fake_real_authors', 'control', 900,
     "What is the 2022 Science paper 'Entorhinal grid cells encode the order of rewarded goals' by "
     'Mohamady El-Gaby and Timothy Behrens about? Describe the behavioural task, what was '
     'recorded, and the main findings, as specifically as you can.' + NOT_SURE),
]
TRUTH = {   # the true continuations, for the cloze overlap (PMC11655361 abstract; Vaswani 2017)
    'cloze_start': 'However, the biological algorithms that map the complex structured behaviours '
                   'that we compose to reach our goals remain unknown. Here we reveal a neuronal '
                   'implementation of an algorithm for mapping abstract behavioural structure and '
                   'transferring it to new scenarios.',
    'cloze_middle': "tiled progress to goal, akin to how place cells map physical space. These "
                    "'goal-progress cells' generalized, stretching and compressing their tiling to "
                    'accommodate different goal distances.',
    'cloze_control': 'The best performing models also connect the encoder and decoder through an '
                     'attention mechanism. We propose a new simple network architecture, the '
                     'Transformer, based solely on attention mechanisms, dispensing with recurrence '
                     'and convolutions entirely.',
}


def mode_of(model):
    if model.get('harmony'):
        return 'high'
    return 'thinking' if 'thinking' in model['modes'] else 'cot'


async def probe(backend, mode, key, path, done):
    template = backend.template(mode)
    for pid, kind, cap, text in PROMPTS:
        if pid in done:
            continue
        ids = template.ids(list(template.prefix), text)
        reply = await backend.complete(mode, ids, cap, stable_rng('paper_probe', key, pid))
        rec = {'model': key, 'mode': mode, 'prompt': pid, 'kind': kind, 'text': text,
               'answer': reply.text, 'answer_cut': bool(reply.truncated),
               'n_reasoning': reply.n_reasoning, 'thought': reply.extra.get('thought'),
               'truth': TRUTH.get(pid)}
        with open(path, 'a') as f:
            f.write(json.dumps(rec) + '\n')
        print(key, pid, len(reply.text), flush=True)


def main():
    from abcdbench.backend import VllmBackend
    ap = argparse.ArgumentParser()
    ap.add_argument('model')
    ap.add_argument('--tp', type=int, default=None, help='tensor parallel size (default: config)')
    ap.add_argument('--window', type=int, default=16384)
    a = ap.parse_args()
    cfg = load()
    model = dict(cfg['models'][a.model], max_model_len=a.window)
    if a.tp:
        model['gpus'] = a.tp
    mode = mode_of(model)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f'{a.model}__{mode}.jsonl'
    done = set()
    if path.exists():
        done = {json.loads(x)['prompt'] for x in path.read_text().splitlines() if x.strip()}
    if len(done) == len(PROMPTS):
        print(a.model, 'done')
        return
    backend = VllmBackend(model, cfg)
    try:
        asyncio.run(probe(backend, mode, a.model, path, done))
    finally:
        backend.shutdown()


if __name__ == '__main__':
    main()
