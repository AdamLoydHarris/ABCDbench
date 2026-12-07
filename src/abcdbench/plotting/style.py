# -*- coding: utf-8 -*-
"""
Created on Mon Oct 26 2026

@author: aharris

Figure tokens and matplotlib setup. Values come from the dataviz skill's reference palette and were
validated with its validate_palette script on 2026-10-26 (light surface #fcfcfb):
- FAMILY, 3 slots, --pairs all: PASS (worst CVD dE 9.2, normal-vision dE 24.0). A 4th slot
  (yellow) FAILS all-pairs against orange (dE 13.7 < 15), so gpt-oss is an ink reference marker.
- aqua sits at 2.74:1 on the surface, so families are always direct-labelled too.
- the blue ramp steps 250/400/550/700 pass as an ordinal ramp.
Re-run the validator before changing any value here (tests/test_style.py pins them).

Encoding rules (docs/PLAN_2026-10-26.md, Figures): hue = family only; size = x position or row
order; mode = facets or marker shape; hint = x position or facets; DA in the family hue vs
controls in MUTED; status colours only for the spatial gate, with an icon and a label.
"""
# %%
from datetime import date
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager

SURFACE, PAGE = '#fcfcfb', '#f9f9f7'
INK, INK_2, MUTED = '#0b0b0b', '#52514e', '#898781'
GRID, BASELINE = '#e1e0d9', '#c3c2b7'

FAMILY = {'qwen3': '#2a78d6', 'gemma3': '#eb6834', 'llama3': '#1baf7a'}
FAMILY_LABEL = {'qwen3': 'Qwen3', 'gemma3': 'Gemma 3', 'llama3': 'Llama 3.x', 'gpt-oss': 'gpt-oss-120b'}
REFERENCE = INK                                   # gpt-oss-120b: ink marker + direct label
BLUE = {100: '#cde2fb', 150: '#b7d3f6', 200: '#9ec5f4', 250: '#86b6ef', 300: '#6da7ec',
        350: '#5598e7', 400: '#3987e5', 450: '#2a78d6', 500: '#256abf', 550: '#1c5cab',
        600: '#184f95', 650: '#104281', 700: '#0d366b'}
STATUS = {'good': '#0ca30c', 'critical': '#d03b3b'}
MARKER = {'action': 'o', 'cot': '^', 'thinking': 'D', 'low': 'D', 'high': 'D'}

PT_PER_PX = 0.75                                  # 96 px per inch, 72 pt per inch
LINE = 2 * PT_PER_PX                              # 2 px lines
MARKER_SIZE = 8 * PT_PER_PX                       # >= 8 px markers
RING = 2 * PT_PER_PX                              # 2 px surface ring around markers
FULL, HALF = 7.2, 3.5                             # figure widths, inches


def font():
    names = {f.name for f in font_manager.fontManager.ttflist}
    return 'Inter' if 'Inter' in names else 'DejaVu Sans'


def setup():
    mpl.rcParams.update({
        'font.family': font(), 'font.size': 9, 'axes.titlesize': 10, 'axes.titleweight': 'bold',
        'axes.titlelocation': 'left', 'axes.labelsize': 9, 'axes.labelcolor': INK_2,
        'xtick.color': MUTED, 'ytick.color': MUTED, 'xtick.labelcolor': INK_2,
        'ytick.labelcolor': INK_2, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
        'axes.edgecolor': BASELINE, 'axes.linewidth': 0.75, 'axes.facecolor': SURFACE,
        'figure.facecolor': SURFACE, 'savefig.facecolor': SURFACE,
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.grid': True, 'axes.grid.axis': 'y', 'grid.color': GRID, 'grid.linewidth': 0.75,
        'grid.linestyle': '-', 'axes.axisbelow': True,
        'lines.linewidth': LINE, 'lines.markersize': MARKER_SIZE,
        'lines.markeredgecolor': SURFACE, 'lines.markeredgewidth': RING,
        'legend.frameon': False, 'legend.fontsize': 8, 'text.color': INK,
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
        'savefig.bbox': 'tight', 'savefig.pad_inches': 0.05})


def save(fig, name, table=None, caption='', root='figures'):
    """figures/<date>_<name>_v<k>.{pdf,svg,png}, k = first unused version (never overwrites);
    the table twin (a pandas DataFrame) and the caption are written beside them."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    stem, k = f'{date.today().isoformat()}_{name}', 1
    while any(root.glob(f'{stem}_v{k}.*')):
        k += 1
    base = root / f'{stem}_v{k}'
    for ext, kw in (('pdf', {}), ('svg', {}), ('png', {'dpi': 300})):
        fig.savefig(f'{base}.{ext}', **kw)
    if table is not None:
        table.to_csv(f'{base}.csv', index=False)
    Path(f'{base}.md').write_text(caption.strip() + '\n')
    plt.close(fig)
    return base
