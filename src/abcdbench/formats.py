# -*- coding: utf-8 -*-
"""
Created on Mon Oct 26 2026

@author: aharris

Four ways of showing location (the spatial test picks one for all ABCD runs), and strict parsers
for moves and cells. The pilot parser took the first N/E/S/W letter anywhere in the reply, so
"Moving East" became N; here only a whole final line counts.

grid      : 3 rows of 3 - 'O' you, 'G' the goal (spatial test only), '.' elsewhere
rowcol    : 'row 2, column 3', rows top to bottom, columns left to right, both 1-3
numbered  : 'cell 6', with the legend 1 2 3 / 4 5 6 / 7 8 9 in the intro
natural   : 'the middle-right cell'
"""
# %%
import re

from abcdbench.maze import ACTIONS, rc

FORMATS = ('grid', 'rowcol', 'numbered', 'natural')
NATURAL = {1: 'top-left', 2: 'top-middle', 3: 'top-right', 4: 'middle-left', 5: 'centre',
           6: 'middle-right', 7: 'bottom-left', 8: 'bottom-middle', 9: 'bottom-right'}

LEGENDS = {
    'grid': "Positions are drawn as 3 rows of 3 cells: 'O' is you and '.' an empty cell. "
            "The top row is north. To name a cell, give its row and column, "
            "e.g. 'row 1, column 3' (rows 1-3 from top to bottom, columns 1-3 from left to right).",
    'rowcol': "Positions are given as row and column: rows 1-3 from top to bottom, "
              "columns 1-3 from left to right.",
    'numbered': "The cells are numbered\n1 2 3\n4 5 6\n7 8 9\nwith cell 1 at the top-left.",
    'natural': "Each cell is named by its place in the grid: top-left, top-middle, top-right, "
               "middle-left, centre, middle-right, bottom-left, bottom-middle, bottom-right.",
}


def grid(you, goal=None):
    rows = []
    for r in range(3):
        cells = []
        for c in range(3):
            node = 3 * r + c + 1
            cells.append('O' if node == you else 'G' if node == goal else '.')
        rows.append(' '.join(cells))
    return '\n'.join(rows)


def name(fmt, node):
    """How a cell is named in text: positions, goals and answers."""
    r, c = rc(node)
    if fmt in ('grid', 'rowcol'):
        return f'row {r + 1}, column {c + 1}'
    if fmt == 'numbered':
        return f'cell {node}'
    return f'the {NATURAL[node]} cell'


def where(fmt, node, goal=None):
    """End of a sentence giving the agent's position: a drawing for grid (with 'G' for a shown
    goal), a name otherwise. 'You are' + where(...) reads 'You are at cell 6.' or 'You are:' then
    the drawing."""
    return ':\n' + grid(node, goal) if fmt == 'grid' else f' at {name(fmt, node)}.'


# %% strict parsers

PARSER = 'v2'           # stamped into every output; Stage 1 jobs up to 2026-10-28 ran v1


def content_lines(text):
    """The reply's lines with content, markdown and symbols stripped from their ends."""
    lines = (re.sub(r'^(?:[^\w(]|_)+|(?:[^\w)]|_)+$', '', ln) for ln in text.strip().splitlines())
    return [ln for ln in lines if ln]


def last_line(text):
    """The reply's last line with content, markdown and symbols stripped from its ends. Lines that
    are only markdown are skipped: Qwen3 often closes with a code block ('### Final Answer:\n```\nE
    \n```'), and the closing fence hid the answer in 44 of 45 unparsed CoT routes (spatial smoke,
    2026-10-27). A heading or a mark in front ('### ✅ Final Answer: **E**') lost 27 of 382 CoT
    moves in spatial smoke v2. A '(' opens a coordinate and a ')' closes one, so both stay."""
    lines = content_lines(text)
    return lines[-1] if lines else ''


ANSWER_WORD = re.compile(r'\b(?:answer|move|moves|route|sequence|path|direction|action|'
                         r'prediction|choice|letter)\b', re.I)
SEPARATOR = re.compile(r'\s*[:=]\s*|\s+(?:is|are)\b\s*:?\s*', re.I)
CONNECTIVE = re.compile(r'^(?:therefore|so|thus|hence|finally)\b\s*[,:]?\s*', re.I)
LATEX = re.compile(r'\\(?:boxed|text|mathrm|mathbf)\{([^{}]*)\}?')


def answer_text(text):
    """
    The reply's answer: its final line without markdown, LaTeX, and leading labels. A label names
    the answer and ends in ':', '=', 'is' or 'are' ('Final Answer: The final answer is', 'The
    shortest sequence of moves is:', 'So, the first move is'), or is a connective ('Therefore,').
    Each label must name the answer itself, so in 'Answer: N, because the goal is S' only
    'Answer:' is one. The parsers take what is left only if it is the answer and nothing else.
    Families word their answers differently. In the Stage 1 pre-flight (2026-10-27) such labels
    hid 29 of the 66 unparsed Llama 3.2 3B CoT routes ('Sequence: S E', 'The shortest sequence of
    moves is: N E') and 10 of the 22 unparsed Gemma 3 4B ones ('The final answer is
    $\\boxed{S E}$'). Rejecting these would charge a family's wording to its navigation.
    """
    line = LATEX.sub(r'\1', last_line(text))
    line = CONNECTIVE.sub('', re.sub(r'[*_`$]|\\[()\[\]]', '', line).strip())
    cut = 0
    for m in SEPARATOR.finditer(line):
        if ANSWER_WORD.search(line[cut:m.start()]):
            cut = m.end()
    return line[cut:].strip()


# v2: readings tried only where v1's finds no answer, so no v1 answer changes (decision
# 2026-10-27). On the 12 models' Stage 1 v1 replies they read 1,002 more CoT moves (Llama 3.1 8B
# 322, Qwen3 1.7B 237, 4B 193, 0.6B 157, Llama 3.2 1B 50, 3B 29, Qwen3 14B 9, 8B 5) and 9 more
# routes, 6 of them replies cut at the cap, which v2 does not parse (backend `answer_cut`); a
# hand-read sample was right (LOG 2026-10-28).
ANSWER_WORD_V2 = re.compile(ANSWER_WORD.pattern + r'|\bstep\b(?!\s*\d)', re.I)
MODAL_MOVE = r'\s+(?:should|would|will|must)\s+(?:move|go)\b\s*:?\s*'     # a label by itself
SEPARATOR_V2 = re.compile(r'\s*[:=]\s*|\s+(?:is|are|should be|would be|will be|must be)\b\s*:?\s*|'
                          + MODAL_MOVE, re.I)
TO_MOVE = re.compile(r'^to\s+(?:move|go)\b\s*', re.I)
WRAPPED = re.compile(r'^[(\[]([^()\[\]]*)[)\]]$')
ASIDE = re.compile(r'^(.*?\S)\s*\(([^()]*)\)$')


def label_cut(line):
    """`answer_text`'s label rule on one line, widened: a label may end in a modal phrase ('So,
    the next move should be S', 'The next step would be to move W') or be a modal move ('So, we
    should move N', 'I will go north'), and 'step' names the answer except before a number
    ('Step 3: N' stays a list item). An unbalanced closing bracket is dropped."""
    line = LATEX.sub(r'\1', line)
    line = CONNECTIVE.sub('', re.sub(r'[*_`$]|\\[()\[\]]', '', line).strip())
    line = re.sub(r'[\s.]+$', '', line)
    if line.endswith(')') and line.count(')') > line.count('('):
        line = line[:-1].rstrip()
    cut = 0
    for m in SEPARATOR_V2.finditer(line):
        if ANSWER_WORD_V2.search(line[cut:m.start()]) or re.fullmatch(MODAL_MOVE, m[0], re.I):
            cut = m.end()
    return TO_MOVE.sub('', line[cut:].strip())


def read_line(line, read):
    """One line as labelled; else without a trailing aside ('**N** (to continue the cycle)'),
    unless the aside gives another answer, labelled or after its last colon ('cell 7 (but this
    is not possible, so: cell 8)')."""
    x = read(label_cut(line))
    if x is not None:
        return x
    m = ASIDE.match(re.sub(r'[*_`]', '', line).strip())
    if m:
        x = read(label_cut(m[1]))
        said = (read(label_cut(m[2])), read(re.split(r'[:=]', m[2])[-1].strip()))
        if x is not None and all(s in (None, x) for s in said):
            return x
    return None


def parse(text, read):
    """
    The reply's answer, as `read` (candidate text -> answer or None) takes it. v1 first: the final
    line as `answer_text` leaves it. Where that is no answer, v2 reads the final line with
    `read_line`; a final line wholly in brackets is unwrapped ('(W)', '(Answer: E)'), and if it
    holds no answer it is a remark and the line above is read ('**N**' then '(One letter on its
    own line)'). Strict as before: 'Moving East', 'N or E', 'N, E' and 'Answer: N, because the
    goal is S' are None.
    """
    x = read(answer_text(text))
    if x is not None:
        return x
    lines = content_lines(text)
    if not lines:
        return None
    m = WRAPPED.match(re.sub(r'[*_`]', '', lines[-1]).strip())
    if not m:
        return read_line(lines[-1], read)
    x = read(label_cut(m[1]))
    if x is None and len(lines) > 1:
        x = read_line(lines[-2], read)
    return x


WORDS = {'NORTH': 'N', 'EAST': 'E', 'SOUTH': 'S', 'WEST': 'W'}


def read_action(answer):
    word = answer.upper()
    return word if word in ACTIONS else WORDS.get(word)


def read_moves(answer):
    moves = [m for m in re.split(r'[\s,;>→-]+', answer.upper()) if m]
    return moves if moves and all(m in ACTIONS for m in moves) else None


def parse_action(text):
    """N/E/S/W from the reply's answer (`parse`): one letter or compass word. Anything else, as
    in 'Moving East', 'N or E' or 'N, E', is None."""
    return parse(text, read_action)


def parse_moves(text):
    """A move sequence from the reply's answer (`parse`): only N/E/S/W letters, separated by
    spaces, commas, dashes or arrows; None otherwise. An empty answer is None, not an empty
    route."""
    return parse(text, read_moves)


SYNONYMS = [(r'\bcentre\b|\bcenter\b|\bcentral\b', 'centre'), (r'\bupper\b', 'top'),
            (r'\blower\b', 'bottom'), (r'\bmid\b', 'middle')]
NATURAL_BY_NAME = {v.replace('-', ' '): k for k, v in NATURAL.items()}
NATURAL_BY_NAME.update({'top centre': 2, 'centre left': 4, 'centre right': 6, 'bottom centre': 8,
                        'middle': 5, 'middle middle': 5, 'centre centre': 5})
# 'none' and 'no reward' added in v2: the probes offer 'unknown', other families may say these
UNKNOWN = re.compile(r"(i )?(don't know|do not know|unknown|not sure|none|no reward)")


def parse_cell(fmt, text):
    """A node (1-9), 'unknown', or None if the reply's answer (`parse`) is not a cell in this
    format. '**Answer: 7**' and 'Therefore, the answer is: unknown' parse; a sentence around the
    cell does not."""
    return parse(text, lambda answer: read_cell(fmt, answer))


def read_cell(fmt, answer):
    line = answer.lower()
    if UNKNOWN.fullmatch(line):
        return 'unknown'
    if fmt in ('grid', 'rowcol'):
        m = re.fullmatch(r'(?:row\s*)?([1-3])\s*,?\s*(?:col(?:umn)?\s*)?([1-3])', line) or \
            re.fullmatch(r'\(\s*([1-3])\s*,\s*([1-3])\s*\)', line)
        return 3 * (int(m[1]) - 1) + int(m[2]) if m else None
    if fmt == 'numbered':
        m = re.fullmatch(r'(?:cell\s*)?([1-9])', line)
        return int(m[1]) if m else None
    line = re.sub(r'\b(the|cell|corner|square)\b', ' ', line.replace('-', ' '))
    for pattern, word in SYNONYMS:
        line = re.sub(pattern, word, line)
    return NATURAL_BY_NAME.get(' '.join(line.split()))
