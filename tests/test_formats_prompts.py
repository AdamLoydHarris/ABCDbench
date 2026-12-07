# -*- coding: utf-8 -*-
"""
Created on Mon Oct 26 2026

@author: aharris

Strict parsing, the four location formats, and the no-priming rule for prompt texts.
"""
import re

import pytest

from abcdbench.formats import FORMATS, name, parse_action, parse_cell, where
from abcdbench.maze import NODES
from abcdbench.prompts import HINTS, LEVELS, PROBES, intro, session_line, step_line


@pytest.mark.parametrize('reply, action', [
    ('E', 'E'), ('**E**', 'E'), ('e.', 'E'), ('East', 'E'), ("Let me think.\nGo west.\nW", 'W'),
    ('Answer: N', 'N'), ('**Answer:** S', 'S'), ('Final Answer: **W**', 'W'), ('Move: east', 'E'),
    ('The correct answer is: **N**', 'N'), ('reasoning\n**Answer: E**', 'E'),
    ('Moving East', None), ('N or E', None), ('', None), ('NE', None), ('Answer: N or E', None),
    ('Answer: N (or: S)', None)])
def test_parse_action_is_strict(reply, action):
    assert parse_action(reply) == action


@pytest.mark.parametrize('reply, action', [
    ('So, the next move should be S.', 'S'), ('So, the next step would be to move W.', 'W'),
    ('Next step: N', 'N'), ('The optimal move is to move E.', 'E'), ('So, we should move N.', 'N'),
    ('I will go north', 'N'), ('So, the optimal move is to move left, which is W.', 'W'),
    ('**W**  \n(W)', 'W'), ('**E**\n(Answer: E)', 'E'), ('**N**\n(One letter on its own line)', 'N'),
    ('**N** (to continue the cycle)', 'N'), ('Answer: N** (stay in cell 3)', 'N'),
    ('**N** (as per the instruction to end with one letter: N, E, S, or W)', 'N'),
    ('so the final answer is: **N**).', 'N'), ('**N**\n(Actually, the answer is S)', 'S'),
    ('Step 3: N', None), ('**N**  (Answer: E)', None), ('The goal is to the north', None),
    ('**N, E, S, or W** → **S**', None), ('N, E, S or W.', None),
    ('I will go north but the goal is S', None)])
def test_v2_reads_answers_v1_missed(reply, action):
    """Stage 1 v1 CoT moves (LOG 2026-10-28): Llama states its move in a sentence, Qwen3 adds a
    bracketed remark or aside. v2 reads these where v1 found nothing; it stays strict where the
    reply names two moves or lists the options."""
    assert parse_action(reply) == action


@pytest.mark.parametrize('fmt', FORMATS)
def test_every_cell_name_parses_back(fmt):
    for node in NODES:
        assert parse_cell(fmt, name(fmt, node)) == node
        assert parse_cell(fmt, 'reasoning first\n' + name(fmt, node)) == node
    assert parse_cell(fmt, 'unknown') == 'unknown'
    assert parse_cell(fmt, 'somewhere near the wall') is None


@pytest.mark.parametrize('fmt, reply, cell', [
    ('numbered', '**Answer: 7**', 7), ('numbered', '**Answer**: **unknown**', 'unknown'),
    ('numbered', 'reasoning\n**Answer: 9**', 9), ('numbered', 'Final answer: cell 4', 4),
    ('natural', 'Answer: the top-left cell', 1), ('rowcol', '**Answer:** row 2, column 3', 6),
    ('numbered', '**Answer: cell 7** (but this is not possible, so: **cell 8**)', None),
    ('numbered', 'Therefore, the answer is: **unknown**.', 'unknown'),
    ('numbered', 'My prediction is cell 4', 4), ('numbered', 'Current cell: 5', None),
    ('numbered', '**Answer: cell 7** (but this is not possible, so the correct answer is: **cell '
                 '8**)', None),
    ('numbered', 'None', 'unknown'), ('numbered', 'Answer: no reward', 'unknown'),
    ('rowcol', 'Answer: row 2, column 3 (the middle-right cell)', 6)])
def test_parse_cell_takes_a_labelled_final_line(fmt, reply, cell):
    assert parse_cell(fmt, reply) == cell


def test_a_closing_code_fence_does_not_hide_the_answer():
    """Qwen3's CoT often ends in a code block (spatial smoke, 2026-10-27)."""
    from abcdbench.formats import parse_moves
    fenced = lambda body: f'reasoning\n\n### Final Answer:\n```\n{body}\n```'   # noqa: E731
    assert parse_moves(fenced('E E S')) == ['E', 'E', 'S']
    assert parse_action(fenced('W')) == 'W'
    assert parse_cell('numbered', fenced('7')) == 7
    assert parse_moves('E E S\n---\n**') == ['E', 'E', 'S']
    assert parse_moves('```\n```') is None and parse_action('') is None


@pytest.mark.parametrize('reply, action', [
    ('### ✅ Final Answer: **E**', 'E'), ('✅ **Answer: S**', 'S'), ('### Final answer: **S**', 'S'),
    ('reasoning\n### ✅ Answer: **W**\n✅', 'W'), ('➡️ **N**', 'N'),
    ('So, the first move is **E**', 'E'), ('### ✅ Final Answer: **E or S**', None)])
def test_a_heading_or_mark_does_not_hide_the_move(reply, action):
    """Qwen3's CoT answers in spatial smoke v2 (2026-10-27): 27 of 382 moves were lost this way."""
    assert parse_action(reply) == action


@pytest.mark.parametrize('reply, action', [
    ('Therefore, the correct answer is S', 'S'), ('So, the answer is: S', 'S'), ('Therefore, N', 'N'),
    ('Therefore: E', 'E'), ('One letter: E', 'E'), ('The letter is N', 'N'),
    ('Final Answer: The final answer is E', 'E'), ('I am now at the goal. My final answer is: N', 'N'),
    ('Since we reached the goal in 3 steps, the correct answer is: E', 'E'),
    ('Answer: N, because the goal is S', None), ('The answer is not N, it is E', None),
    ('S is the best letter to move in this situation', None), ('N, E', None), ('A', None),
    ('G', None), ('The goal is S', None)])
def test_labels_in_any_wording_name_the_move(reply, action):
    """Llama 3.2 3B and Gemma 3 4B CoT moves in the Stage 1 pre-flight (2026-10-27): a label may be
    any text that names the answer; an 'is' after other words is not a label."""
    assert parse_action(reply) == action


def test_routes_in_any_wording():
    from abcdbench.formats import parse_moves
    assert parse_moves('The shortest sequence of moves is: N E E') == ['N', 'E', 'E']
    assert parse_moves("Here's the sequence of moves: N E E S") == ['N', 'E', 'E', 'S']
    assert parse_moves('Sequence: S E S E') == ['S', 'E', 'S', 'E']
    assert parse_moves('Final Answer: The final answer is $\\boxed{S E}$') == ['S', 'E']
    assert parse_moves('The optimal path is: W, W') == ['W', 'W']
    assert parse_moves('N -> E -> E') == ['N', 'E', 'E'] and parse_moves('N-E') == ['N', 'E']
    assert parse_moves('D R') is None and parse_moves('N D D R') is None
    assert parse_moves('Down Down East') is None
    assert parse_moves('This sequence takes us from the starting position to the goal') is None
    assert parse_moves('Your goal is row 1, column 1') is None


def test_a_route_may_carry_a_label():
    from abcdbench.formats import parse_moves
    assert parse_moves('Answer: S') == ['S']
    assert parse_moves('reasoning\n**Final answer:** E, E, S') == ['E', 'E', 'S']
    assert parse_moves('### ✅ Route: N W') == ['N', 'W']
    assert parse_moves('**N E E** (or any equivalent sequence of moves)') == ['N', 'E', 'E']
    assert parse_moves('So, the optimal path would be: N, E') == ['N', 'E']
    assert parse_moves('N E (or: E N)') is None
    assert parse_moves('Moving East') is None and parse_moves('Answer: go east') is None
    assert parse_cell('rowcol', '### ✅ Answer: (3, 2)') == 8


def test_cell_synonyms():
    assert parse_cell('natural', 'Upper left corner') == 1
    assert parse_cell('natural', 'the center') == 5
    assert parse_cell('rowcol', '(3, 2)') == 8
    assert parse_cell('numbered', '7') == 7 and parse_cell('numbered', '10') is None


def test_grid_positions_have_no_trailing_full_stop():
    assert where('grid', 5) == ':\n. . .\n. O .\n. . .'
    assert where('numbered', 6) == ' at cell 6.'
    assert step_line(3, 'N', 1, 2, 'natural') == \
        'Step 3: moved N, reward +1, now at the top-middle cell.'
    assert step_line(4, None, 0, 2, 'rowcol') == \
        'Step 4: no valid move, reward +0, now at row 1, column 2.'


def test_hypothesis_line_precedes_the_session_header():
    text = session_line(3, 5, 'numbered', hypothesis='Rewards  move\naround.')
    assert text == ('Your hypothesis at the end of session 2: "Rewards move around."\n'
                    'Session 3 of 20. You are at cell 5.')


PRIMING = r'sequen|order|loop|locat|repeat|cycl|\bfour\b'


@pytest.mark.parametrize('fmt', FORMATS)
def test_nothing_below_h3_primes_the_structure(fmt):
    for level in LEVELS[:3]:
        text = intro(level, fmt)
        assert not re.search(PRIMING, text, re.I), (level, fmt)
        assert not re.search(r'\d', text.split('\n\n')[0]), (level, fmt)   # hint sentences
    for text in PROBES.values():
        assert not re.search(PRIMING, text, re.I)
    assert re.search(PRIMING, HINTS['H3'], re.I)


def test_hint_levels_are_cumulative():
    texts = [intro(level, 'numbered') for level in LEVELS]
    for lower, higher in zip(texts, texts[1:]):
        assert higher.split('\n\n')[0].startswith(lower.split('\n\n')[0])


def test_every_model_mode_has_its_texts():
    """gpt-oss runs 'low' and 'high'; every mode in models.yaml needs an instruction and probes"""
    from abcdbench.config import load
    from abcdbench.prompts import SPATIAL, instruction, probe, text_mode
    for key, model in load()['models'].items():
        for mode in model['modes']:
            assert instruction(mode) and all(probe(kind, mode) for kind in PROBES), (key, mode)
            assert text_mode(mode) in SPATIAL['open_endings'], (key, mode)
