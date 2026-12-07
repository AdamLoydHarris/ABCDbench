# -*- coding: utf-8 -*-
"""
Created on Wed Oct 28 2026

@author: aharris

The Stage 1 table under parser v2 and config v2 (decisions 2026-10-27, LOG 2026-10-28). It merges
two output folders:
- v2 (data/spatial_v2): CoT in every form and action-only routes, rerun, and every form of the
  models first run under v2 (Qwen3 32B, Gemma 3 27B, Llama 3.3 70B);
- v1 (data/spatial): the cells v2 does not change, as they are. Action-only and thinking moves
  (closed, told) are read from the letter distribution, not parsed: none of the 486 moves read
  from text differ under v2. Thinking and gpt-oss routes are single replies, re-scored here with
  v2: a reply of 63 or more tokens (the model's tokenizer) reached the 64-token cap and is no
  route.
Cued routes (v2 action-only) are read from their first line, the text right after 'Answer:'
(`first_line`).
One row per model, mode, format and form: rate, n, a 95% Wilson interval (lo, hi) where every trial
scores 0 or 1 (routes, step by step, deep; not the told loop), unparsed and cut shares, source,
the prompt hash, and for the deep check the history's length in the model's tokens (depth).
Written once as frozen JSON for the Stage 1 figures and the format choice.
Given one folder, every cell is read from it as v2: the RESTATE gate (data/spatial_v3_restate,
step by step and deep in row and column, LOG 2026-10-29), whose rows carry RESTATE_HASH.

    python -m abcdbench.analysis.stage1 data/spatial data/spatial_v2 results/stage1_v2.json
    python -m abcdbench.analysis.stage1 data/spatial_v3_restate results/stage1_restate_v1.json
"""
# %%
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from abcdbench.formats import PARSER, content_lines, label_cut, parse_moves, read_moves
from abcdbench.spatial import read_records, route_score

ROUTE_CAP = 64


def from_v2(mode, form):
    """Cells that only v2 may fill: they depend on the parser, the CoT cap or the route cue."""
    return mode == 'cot' or (mode == 'action' and form == 'open')


def base(form):
    """The form a '-yarn' variant scores as (YaRN check, decision 2026-11-09)."""
    return form.removesuffix('-yarn')


TOLD_LEGS = 9     # 1 + 4 x laps (configs: spatial told_loop laps 2); every trial plans 9 legs


def score(record, form):
    """Told loop: shortest legs over the 9 planned legs (fixed 2026-12-03, neon audit item 1.1:
    it was the mean over COMPLETED legs, so a trial stuck after one shortest leg scored 1.0, not
    0.11; 132 of 179 cells were inflated by > 0.05). Other forms: success, 0 or 1."""
    if base(form) == 'told':
        assert len(record['legs_shortest']) <= TOLD_LEGS
        return sum(record['legs_shortest']) / TOLD_LEGS
    return float(record['success'])


def wilson(k, n, z=1.96):
    """95% Wilson interval for k successes in n trials."""
    p, d = k / n, 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (0.0 if k == 0 else float(centre - half)), (1.0 if k == n else float(centre + half))


def rescore_routes(records, count_tokens):
    """v1 routes under v2: unparsed if cut at the cap, else the v2 parser's reading."""
    out = []
    for r in records:
        cut = count_tokens(r['text'] or '') >= ROUTE_CAP - 1
        moves = None if cut else parse_moves(r['text'] or '')
        out.append({**r, 'moves': moves, 'answer_cut': cut,
                    **route_score(r['key'][4], r['key'][5], moves)})
    return out


def first_line(records):
    """Cued routes: the answer is the first line after 'Answer:'. A route there stands even if an
    explanation after it reached the cap (Qwen3 4B: '**W S W S**' then 'Explanation: ...', 50 of
    its 576 routes, LOG 2026-10-28); a route cut before its line ends is still none. Where the
    first line is no route, the runner's reading stands."""
    out = []
    for r in records:
        text = r['text'] or ''
        lines = content_lines(text)
        ended = not r.get('answer_cut') or '\n' in text.lstrip()
        moves = read_moves(label_cut(lines[0])) if r.get('cued') and lines and ended else None
        if moves is not None:
            r = {**r, 'moves': moves, 'answer_cut': False,
                 **route_score(r['key'][4], r['key'][5], moves)}
        out.append(r)
    return out


def shares(records, form):
    """(unparsed, cut) shares: of routes for open, of steps otherwise."""
    if base(form) == 'open':
        return (np.mean([r['moves'] is None for r in records]),
                np.mean([bool(r.get('answer_cut')) for r in records]))
    actions = [a for r in records for a in r['actions']]
    reads = [x for r in records for x in r['reads']]
    return np.mean([a is None for a in actions]), np.mean([bool(x['truncated']) for x in reads])


def rows(v1, v2, tokenizer=None):
    """`v1` None: every cell from `v2`. `tokenizer(model)` -> a token counter, for the re-scored
    routes."""
    stems = {p.stem for root in (v1, v2) if root for p in Path(root).glob('*.jsonl')}
    out, missing = [], []
    for stem in sorted(stems):
        model, mode, fmt, form = stem.split('__')
        if (Path(v2) / f'{stem}.jsonl').exists():
            records, source = read_records(Path(v2) / f'{stem}.jsonl'), 'v2'
            assert all(r.get('parser') == PARSER for r in records), stem
            if any(r.get('cued') for r in records):
                records, source = first_line(records), 'v2, cued: first line'
        elif from_v2(mode, form):
            missing.append(stem)
            continue
        elif form == 'open':
            records = rescore_routes(read_records(Path(v1) / f'{stem}.jsonl'), tokenizer(model))
            source = 'v1, re-scored'
        else:
            records, source = read_records(Path(v1) / f'{stem}.jsonl'), 'v1'
        unparsed, cut = shares(records, form)
        scores = [score(r, form) for r in records]
        lo, hi = (None, None) if base(form) == 'told' else wilson(sum(scores), len(scores))
        out.append({'model': model, 'mode': mode, 'format': fmt, 'form': form,
                    'rate': float(np.mean(scores)), 'n': len(records), 'lo': lo, 'hi': hi,
                    'unparsed': float(unparsed), 'cut': float(cut), 'source': source,
                    'prompt_hash': ','.join(sorted({r.get('prompt_hash') or '' for r in records})),
                    'depth': max(r['depth'] for r in records) if base(form) == 'deep' else None})
    return out, missing


def table(root):
    """One output folder read as it is, without the merge: rate and n per cell."""
    out = []
    for path in sorted(Path(root).glob('*.jsonl')):
        model, mode, fmt, form = path.stem.split('__')
        records = read_records(path)
        out.append({'model': model, 'mode': mode, 'format': fmt, 'form': form,
                    'rate': float(np.mean([score(r, form) for r in records])), 'n': len(records)})
    return pd.DataFrame(out)


def load_table(source):
    """A frozen Stage 1 table (`main`'s JSON), or one output folder read as it is."""
    if str(source).endswith('.json'):
        return pd.DataFrame(json.loads(Path(source).read_text())['rows'])
    return table(source)


def hf_counter(model):
    from transformers import AutoTokenizer

    from abcdbench.config import load
    m = load()['models'][model]
    tok = AutoTokenizer.from_pretrained(m['hf'], revision=m.get('revision'))
    return lambda text: len(tok.encode(text, add_special_tokens=False))


def main():
    """Args: the v1 and v2 folders and the output JSON, or one folder and the output JSON."""
    *roots, path = sys.argv[1:]
    v1, v2 = roots if len(roots) == 2 else (None, roots[0])
    path = Path(path)
    assert not path.exists(), f'{path} exists: write a new version'
    table, missing = rows(v1, v2, hf_counter)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({'v1': v1, 'v2': v2, 'parser': PARSER, 'missing': missing,
                                'rows': table}, indent=1))
    print(f'{len(table)} cells -> {path}; missing from v2: {missing}')


if __name__ == '__main__':
    main()
