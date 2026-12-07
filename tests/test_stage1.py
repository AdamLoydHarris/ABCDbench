# -*- coding: utf-8 -*-
"""
Created on Wed Oct 28 2026

@author: aharris

The Stage 1 merge (analysis.stage1): v2 cells come from the v2 folder; cells that depend on the
parser, the CoT cap or the route cue are missing until v2 has them; v1 moves are kept; v1
thinking routes are re-scored, and a reply long enough to have reached the cap is no route; a
cued route is its first line; one folder alone (the RESTATE gate) is read as v2.
"""
import asyncio
import json

from abcdbench.analysis.stage1 import first_line, rows, wilson
from abcdbench.formats import PARSER
from abcdbench.spatial import run_spatial

from test_spatial import OracleMock


def write(path, records):
    path.write_text(''.join(json.dumps(r) + '\n' for r in records))


def test_the_merge_takes_each_cell_from_the_right_place(tmp_path):
    v1, v2 = tmp_path / 'v1', tmp_path / 'v2'
    asyncio.run(run_spatial(OracleMock(), 'mock', ['action'], ['numbered'], ['open', 'closed'], v1,
                            repeats=1))
    routes = [json.loads(line) for line in open(v1 / 'mock__action__numbered__open.jsonl')]
    thinking = [{**r, 'key': ['mock', 'thinking'] + r['key'][2:]} for r in routes]
    thinking[0]['text'] = 'Let me explain the route step by step ' * 10 + thinking[0]['text']
    write(v1 / 'mock__thinking__numbered__open.jsonl', thinking)
    words = lambda model: (lambda text: len(text.split()))                 # noqa: E731

    table, missing = rows(v1, v2, words)
    by = {(r['mode'], r['form']): r for r in table}
    assert missing == ['mock__action__numbered__open']                    # cued routes: v2 only
    assert by['action', 'closed']['source'] == 'v1' and by['action', 'closed']['rate'] == 1.0
    t = by['thinking', 'open']
    assert t['source'] == 'v1, re-scored' and t['n'] == 72
    assert t['rate'] == 71 / 72 and t['cut'] == 1 / 72 and t['unparsed'] == 1 / 72

    asyncio.run(run_spatial(OracleMock(), 'mock', ['action'], ['numbered'], ['open'], v2,
                            repeats=1))
    table, missing = rows(v1, v2, words)
    assert not missing
    assert {(r['mode'], r['form']): r['source'] for r in table}['action', 'open'] == 'v2'


def test_a_cued_route_is_its_first_line(tmp_path):
    """Qwen3 4B answers after the cue, then explains until the cap: the route stands. A route cut
    before its line ends, and an uncued reply, keep the runner's reading."""
    def route(text, cut, cued=True, i=0):
        return {'key': ['mock', 'action', 'numbered', 'open', 1, 3, i], 'text': text,
                'answer_cut': cut, 'cued': cued, 'moves': None, 'end': 1, 'success': False,
                'parser': PARSER}
    records = [route('**E E**  \n\nExplanation:  \n- Start at cell 1.  \n- Move', True),
               route(' E N\n\nExplanation: the goal is two cells east.', False),
               route(' E E E E E E E E', True),
               route('**E E**  \n\nExplanation:  \n- Start at cell 1.', True, cued=False)]
    read = first_line(records)
    assert [r['moves'] for r in read] == [['E', 'E'], ['E', 'N'], None, None]
    assert [r['success'] for r in read] == [True, False, False, False]
    assert [r['answer_cut'] for r in read] == [False, False, True, True]

    v1, v2 = tmp_path / 'v1', tmp_path / 'v2'
    v1.mkdir(), v2.mkdir()
    write(v2 / 'mock__action__numbered__open.jsonl', [{**r, 'key': r['key'][:6] + [i]}
                                                      for i, r in enumerate(records[:3])])
    (cell,), missing = rows(v1, v2)
    assert not missing and cell['source'] == 'v2, cued: first line'
    assert cell['rate'] == 1 / 3 and cell['unparsed'] == 1 / 3 and cell['cut'] == 1 / 3


def test_wilson_intervals():
    """Binary forms get a 95% Wilson interval; known values, and the interval stays in [0, 1]."""
    lo, hi = wilson(0, 72)
    assert lo == 0.0 and abs(hi - 0.0507) < 1e-3
    lo, hi = wilson(144, 144)
    assert abs(lo - 0.974) < 1e-3 and hi == 1.0
    lo, hi = wilson(129, 144)
    assert lo < 129 / 144 < hi and abs(lo - 0.835) < 1e-3 and abs(hi - 0.936) < 1e-3


def test_one_folder_is_read_as_v2(tmp_path):
    """The RESTATE gate (LOG 2026-10-29): every cell from one folder, as v2, its rows stamped with
    the variant's prompt hash; only the deep check has a depth."""
    from abcdbench import prompts
    asyncio.run(run_spatial(OracleMock(), 'mock', ['action'], ['numbered'], ['closed', 'deep'],
                            tmp_path, repeats=1, restate=True))
    table, missing = rows(None, tmp_path)
    assert not missing and sorted((r['form'], r['source']) for r in table) == \
        [('closed', 'v2'), ('deep', 'v2')]
    assert all(r['prompt_hash'] == prompts.RESTATE_HASH and r['rate'] == 1.0 for r in table)
    assert all((r['depth'] is not None) == (r['form'] == 'deep') for r in table)


def test_told_loop_scores_over_the_nine_planned_legs():
    """Neon audit 2026-12-01, item 1.1 (fixed 2026-12-03): a trial stuck after one shortest leg
    scores 1/9, not 1.0; a full trial with 7 shortest legs scores 7/9."""
    from abcdbench.analysis.stage1 import score
    assert score({'legs_shortest': [True]}, 'told') == 1 / 9
    assert score({'legs_shortest': []}, 'told') == 0.0
    assert score({'legs_shortest': [True] * 7 + [False] * 2}, 'told') == 7 / 9
    assert score({'legs_shortest': [True] * 3}, 'told-yarn') == 3 / 9
