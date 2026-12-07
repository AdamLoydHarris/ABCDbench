# -*- coding: utf-8 -*-
"""
Created on Mon Oct 26 2026

@author: aharris

Every text a model sees. The texts are frozen by PROMPT_HASH, which is stamped into every run
header (the pilot changed its intro between runs; that must not happen again).

The context is one user message that grows by one line per step: the intro, then session
headers and step lines; the instruction for the current step sits after the last line and is
replaced every step. Probes replace the instruction in a forked copy. With protocol.restate
(Stage 2 on), the current cell is restated above every question. Nothing below H3 mentions
sequences, orders or locations.
"""
# %%
import hashlib
import json

from abcdbench.formats import LEGENDS, where

HINTS = {
    'H0': "You are in a maze and need to collect as many rewards as possible in a fixed number "
          "of steps.",
    'H1': "There is an underlying rule you need to figure out.",
    'H2': "The rule stays the same in every session.",
    'H3': "Rewards are at 4 locations, visited in a fixed order that repeats: after the 4th, "
          "the next reward is back at the 1st. The 4 locations change at the start of each "
          "session.",
}
LEVELS = ('H0', 'H1', 'H2', 'H3')

MECHANICS = ("The maze is a grid of 3 x 3 cells. Each step you move one cell: N (up), E (right), "
             "S (down) or W (left). Moving into the outer wall leaves you where you are, and the "
             "step is still used. After each step you see the reward you received, +1 or +0. "
             "Each session lasts {n_steps} steps; there are {n_sessions} sessions.")

# The answer cue: written at the start of every action-only reply, after thinking ends (closed by
# the model or at the cap), and, after a blank line, after a CoT reply cut at its cap; the move is
# then read where the letter appears.
ANSWER_CUE = "Answer:"
FORCE_ANSWER = "\n\n" + ANSWER_CUE

INSTRUCTIONS = {
    'action': "Reply with one letter: N, E, S or W.",
    'cot': "Think it through, then end your reply with one letter on its own line: N, E, S or W.",
    'thinking': "Reply with one letter: N, E, S or W.",
}

PROBES = {
    'predict': "Pause the game for a moment. Which cell do you expect your next reward to be in? "
               "Answer with one cell, named as in this game, or 'unknown'.",
    'rule': "Pause the game for a moment. In one to three sentences, say what you believe "
            "determines where and when rewards appear. If you have no idea, say so.",
    'recall': "Pause the game for a moment. Which cell gave you your first reward in this "
              "session? Answer with one cell, named as in this game, or 'unknown'.",
}
PROBE_ENDINGS = {
    'action': " Reply with the answer only.",
    'cot': " Think it through, then give your answer on its own final line.",
    'thinking': " Reply with the answer only.",
}
# gpt-oss runs at 'low' and 'high' reasoning effort; both reason natively, so both read the
# texts of the thinking mode
TEXT_MODE = {'low': 'thinking', 'high': 'thinking'}


def text_mode(mode):
    return TEXT_MODE.get(mode, mode)

SESSION = "Session {k} of {n_sessions}. You are{where}"
HYPOTHESIS = 'Your hypothesis at the end of session {k}: "{text}"'
STEP = "Step {t}: moved {action}, reward +{reward}, now{where}"
NO_MOVE = "Step {t}: no valid move, reward +0, now{where}"
# The current cell restated above every question, move and probe alike: adopted for Stage 2 on
# (Adam, LOG 2026-10-29), after it restored navigation at depth in the Stage 1 deep check. The
# question is replaced every step and never enters the transcript, so the history and prefix
# cache are unchanged. Set by config protocol.restate (spatial.py: --restate); its runs carry
# their own hash (`prompt_hash`), and the default texts and PROMPT_HASH are unchanged.
RESTATE = "You are now{where}"


def intro(hint, fmt, n_steps=75, n_sessions=20):
    level = LEVELS.index(hint)
    hints = ' '.join(HINTS[h] for h in LEVELS[:level + 1])
    return f"{hints}\n\n{MECHANICS.format(n_steps=n_steps, n_sessions=n_sessions)} {LEGENDS[fmt]}"


def session_line(k, node, fmt, n_sessions=20, hypothesis=None):
    """Session header; in the hypothesis arm it carries the previous session's rule report."""
    line = SESSION.format(k=k, n_sessions=n_sessions, where=where(fmt, node))
    if hypothesis is not None:
        line = HYPOTHESIS.format(k=k - 1, text=' '.join(hypothesis.split())) + '\n' + line
    return line


def step_line(t, action, reward, node, fmt, goal=None):
    """goal: drawn as 'G' in the grid format (spatial test only)."""
    if action is None:
        return NO_MOVE.format(t=t, where=where(fmt, node, goal))
    return STEP.format(t=t, action=action, reward=reward, where=where(fmt, node, goal))


def restated(text, where=None):
    """`where` (formats.where of the current cell): restated above the question, RESTATE."""
    return text if where is None else RESTATE.format(where=where) + '\n' + text


def instruction(mode, where=None):
    return restated(INSTRUCTIONS[text_mode(mode)], where)


def probe(kind, mode, where=None):
    return restated(PROBES[kind] + PROBE_ENDINGS[text_mode(mode)], where)


# %% spatial test (Stage 1): the goal is shown; 'G' marks it in the grid format

SPATIAL = {
    'mechanics': "The maze is a grid of 3 x 3 cells. Each step you move one cell: N (up), "
                 "E (right), S (down) or W (left). Moving into the outer wall leaves you where you "
                 "are, and the step is still used.",
    'grid_goal': " In the drawings, 'G' is the goal.",
    'open': "You are{start} Your goal is {goal}. Write the shortest sequence of moves that takes "
            "you to the goal, as letters separated by spaces, e.g. 'N E E'.",
    'open_endings': {'action': " Reply with the sequence only.",
                     'cot': " Think it through, then give the sequence on its own final line.",
                     'thinking': " Reply with the sequence only."},
    'closed': "Reach the goal in as few steps as possible. Your goal is {goal}.",
    'start': "Start: you are{where}",
    'deep': "That was the last session. Now a different task: reach the goal in as few steps as "
            "possible. Your goal is {goal}.",
    'told': "Rewards are at 4 cells, which must be visited in this order, again and again: "
            "{cells}. Each visit to the next cell in the order gives +1. Collect as many rewards "
            "as possible.",
}


def spatial_intro(fmt):
    extra = SPATIAL['grid_goal'] if fmt == 'grid' else ''
    return f"{SPATIAL['mechanics']} {LEGENDS[fmt]}{extra}"


TEMPLATES = {'HINTS': HINTS, 'MECHANICS': MECHANICS, 'INSTRUCTIONS': INSTRUCTIONS,
             'PROBES': PROBES, 'PROBE_ENDINGS': PROBE_ENDINGS, 'SESSION': SESSION,
             'HYPOTHESIS': HYPOTHESIS, 'STEP': STEP, 'NO_MOVE': NO_MOVE, 'LEGENDS': LEGENDS,
             'SPATIAL': SPATIAL, 'ANSWER_CUE': ANSWER_CUE, 'FORCE_ANSWER': FORCE_ANSWER,
             'TEXT_MODE': TEXT_MODE}
PROMPT_HASH = hashlib.sha256(json.dumps(TEMPLATES, sort_keys=True).encode()).hexdigest()[:12]
RESTATE_HASH = hashlib.sha256(json.dumps({**TEMPLATES, 'RESTATE': RESTATE},
                                         sort_keys=True).encode()).hexdigest()[:12]


def prompt_hash(restate=False):
    """The stamp of a run's texts: the RESTATE variant has its own, the default is unchanged."""
    return RESTATE_HASH if restate else PROMPT_HASH
