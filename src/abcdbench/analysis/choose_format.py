# -*- coding: utf-8 -*-
"""
Created on Mon Oct 26 2026

@author: aharris

Stage 1 decision: the ABCD format is the one with the best mean closed-loop shortest-path rate over
the model-mode pairs that can run every format (Gemma 3 1B, numbered only, does not vote). Then the
gate: >= 0.9 closed-loop in the chosen format, per model-mode pair (failures run but are flagged).

    python -m abcdbench.analysis.choose_format results/stage1_v2.json   (or an output folder)
"""
# %%
import sys

from abcdbench.analysis.stage1 import load_table
from abcdbench.config import load
from abcdbench.formats import FORMATS


def choose(df, models, gate=0.9):
    closed = df[df.form == 'closed']
    voters = [m for m in closed.model.unique() if 'formats' not in models[m]]
    means = (closed[closed.model.isin(voters)].groupby('format').rate.mean()
             .reindex(FORMATS))
    chosen = means.idxmax()
    gates = (closed[closed.format == chosen].set_index(['model', 'mode']).rate >= gate)
    return chosen, means, gates


def main():
    cfg = load()
    df = load_table(sys.argv[1] if len(sys.argv) > 1 else 'data/spatial')
    chosen, means, gates = choose(df, cfg['models'], cfg['spatial']['gate'])
    print('| format | mean closed-loop rate, voters only |\n|---|---|')
    for fmt, v in means.items():
        print(f'| {fmt}{" (chosen)" if fmt == chosen else ""} | {v:.3f} |')
    print('\n| model | mode | passes the gate |\n|---|---|---|')
    for (model, mode), ok in gates.items():
        print(f'| {model} | {mode} | {"yes" if ok else "NO, flagged"} |')


if __name__ == '__main__':
    main()
