# -*- coding: utf-8 -*-
"""
Created on Mon Oct 26 2026

@author: aharris

Read one run's attempt files into sessions. A probe counts only if the same attempt completed what
it belongs to: a prediction its step, a rule or recall report its session. Probes orphaned by a
kill are dropped, and the probe of the attempt that completed the step is kept.
"""
# %%
import json
from pathlib import Path


def read_attempt(path):
    out = []
    for line in Path(path).read_text().splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def load_run(run_dir):
    run_dir = Path(run_dir)
    attempts = sorted(run_dir.glob('attempt_*.jsonl'), key=lambda p: int(p.stem.split('_')[1]))
    header, steps, probes, ends = None, {}, {}, {}
    for path in attempts:
        records = read_attempt(path)
        done_steps = {(r['session'], r['step']) for r in records if r['type'] == 'step'}
        done_sessions = {r['session'] for r in records if r['type'] == 'session_end'}
        for r in records:
            if r['type'] == 'header' and header is None:
                header = r
            elif r['type'] == 'step':
                steps[(r['session'], r['step'])] = r
            elif r['type'] == 'session_end':
                ends[r['session']] = r
            elif r['type'] == 'probe':
                kept = ((r['session'], r['step']) in done_steps if r['kind'] == 'predict'
                        else r['session'] in done_sessions)
                if kept:
                    probes[(r['session'], r['step'], r['kind'])] = r

    sessions = []
    for k, task in enumerate(header['tasks'], start=1):
        records = [steps[key] for key in sorted(steps) if key[0] == k]
        sessions.append({
            'session': k, 'goals': tuple(task['goals']), 'start': task['start'],
            'path': [task['start']] + [r['node'] for r in records],
            'steps': records, 'complete': k in ends,
            'predictions': {t: p['cell'] for (s, t, kind), p in probes.items()
                            if s == k and kind == 'predict'},
            'rule': probes.get((k, records[-1]['step'] if records else 0, 'rule')),
            'recall': probes.get((k, records[-1]['step'] if records else 0, 'recall'))})
    return {'header': header, 'sessions': sessions}
