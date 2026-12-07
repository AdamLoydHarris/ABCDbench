"""Room left for Qwen3 thinking at the end of each session, per format: window - (transcript so far
+ hypothesis lines + the longest tail + answer room). The backend clips the thinking cap to this.
Worst case as in tests/test_templates.py: H3 intro, hypothesis arm with 128-token reports.

    . sbatch/env.sh; python thinking_room.py
"""
import sys

import numpy as np

sys.path.insert(0, 'tests')
from test_templates import CFG, make_template, transcript  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

from abcdbench import prompts  # noqa: E402
from abcdbench.backend import ANSWER_ROOM  # noqa: E402

model = CFG['models']['qwen3-8b']
tok = AutoTokenizer.from_pretrained(model['hf'], revision=model['revision'])
g, p = CFG['generation'], CFG['protocol']
template, encode = make_template(tok, model, 'thinking')
tails = [prompts.instruction('thinking')] + [prompts.probe(k, 'thinking') for k in prompts.PROBES]
tail = max(len(encode(t)) for t in tails) + len(template.suffix)
report = len(encode(prompts.HYPOTHESIS.format(k=19, text='') + '\n')) + g['report_cap']
print('| format | arm, hint | first session clipped below 8,192 | room at the end of session 20 |')
print('|---|---|---|---|')
for fmt in ['grid', 'rowcol', 'numbered', 'natural']:
    for arm, hint in [('hypothesis', 'H3'), ('plain', 'H3'), ('plain', 'H1')]:
        rooms = []
        for seed in range(5):
            segs = transcript(fmt, p['n_sessions'], p['n_steps'], seed=seed, hint=hint)
            n = len(template.prefix) + len(encode(segs[0]))
            per = p['n_steps'] + 1                            # header + 75 step lines per session
            room = []
            for k in range(p['n_sessions']):
                n += sum(len(encode(s)) for s in segs[1 + k * per: 1 + (k + 1) * per])
                hyp = report * k if arm == 'hypothesis' else 0
                room.append(40960 - (n + hyp + tail + ANSWER_ROOM))
            rooms.append(room)
        room = np.min(rooms, axis=0)
        first = next((k + 1 for k, r in enumerate(room) if r < g['thinking_cap']), None)
        print(f"| {fmt} | {arm}, {hint} | {first or 'never'} | {room[-1]:,} |")
