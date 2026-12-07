# -*- coding: utf-8 -*-
"""
Created on Thu Dec 3 2026

@author: aharris

Shared pieces of the rule-report figures (plan 2026-12-03; analysis/hypotheses.py freeze).

Colour jobs:
- theme identity: the dataviz reference categorical order, 8 slots (validated 2026-12-03 on
  #fcfcfb, adjacent pairs: worst CVD dE 11.8, normal-vision 20.5; contrast WARN for orange, aqua,
  yellow and magenta, so every theme mark carries a visible label or number). Used only where
  themes sit side by side (stacks, alluvial strata); never in a scatter, where all pairs meet
  and only 3 hues pass: the maps carry theme identity by position and label, not colour.
- arm: family hue (Qwen blue, gpt-oss ink, as every Stage 2 figure), mode by lightness step.
"""
# %%
import json
from pathlib import Path

from abcdbench.plotting import style

THEME = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']
OTHER = '#c3c2b7'
ARM_COLOR = {   # family hue, mode by step: Qwen blue ramp 250/400/550/700; gpt-oss ink greys
    ('qwen3-8b', 'action', None): style.BLUE[250], ('qwen3-8b', 'cot', None): style.BLUE[400],
    ('qwen3-8b', 'thinking', 16384): style.BLUE[550],
    ('qwen3-8b', 'thinking', 'uncapped'): style.BLUE[700],
    ('gpt-oss-120b', 'low', None): '#a3a29b', ('gpt-oss-120b', 'high', 8192): '#66655f',
    ('gpt-oss-120b', 'high', 'uncapped'): style.INK}
ARM_SHORT = {('qwen3-8b', 'action', None): 'Qwen action', ('qwen3-8b', 'cot', None): 'Qwen CoT',
             ('qwen3-8b', 'thinking', 16384): 'Qwen think 16k',
             ('qwen3-8b', 'thinking', 'uncapped'): 'Qwen think, no cap',
             ('gpt-oss-120b', 'low', None): 'gpt-oss low',
             ('gpt-oss-120b', 'high', 8192): 'gpt-oss high 8k',
             ('gpt-oss-120b', 'high', 'uncapped'): 'gpt-oss high, no cap'}
HINT_SHORT = {'H1': 'H1', 'H1+hyp': 'H1 + hyp.', 'H3': 'H3'}


def load(path):
    """The freeze, with arms as tuples (JSON keeps them as lists; None caps stay None)."""
    f = json.loads(Path(path).read_text())
    f['arms'] = [tuple(a) for a in f['arms']]
    for key in ('shares', 'persistence', 'flows'):
        for row in f[key]:
            row['arm'] = tuple(row['arm'])
    for r in f['reports']:
        r['arm'] = (r['model'], r['mode'], r['cap'])
    return f


def theme_color(t, k):
    """A theme's hue; past 8 themes the smallest fold into OTHER."""
    return THEME[t] if t < len(THEME) else OTHER


def theme_name(f, t, width=None):
    name = f['themes'][t]['name'] or f'theme {t + 1}'
    return name if width is None or len(name) <= width else name[:width - 1] + '…'


def share(f, a, h, block, t):
    for row in f['shares']:
        if row['arm'] == a and row['hint'] == h and row['block'] == block and row['theme'] == t:
            return row
    return None
