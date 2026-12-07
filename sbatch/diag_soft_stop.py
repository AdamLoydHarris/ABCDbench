# -*- coding: utf-8 -*-
"""
Created on Fri Oct 30 2026

@author: aharris

Diagnostic for the thinking cap (LOG 2026-10-30; Adam: test the soft stop first). Stage 2 moves
read after a thought cut at the cap bump the wall far more often than moves the model reached
itself. Qwen3's own thinking budget (technical report, section 4.3) ends a cut thought with a
sentence before </think>; the runner cuts it bare. On capped steps logged in Stage 2, each request
is rebuilt with the runner's Run methods (as data/diag/stage2_restate_check_2026-10-29.py does),
the thought is re-encoded from its logged text, and the move letter is read three ways:
- bare  : closed as the runner closes it, then 'Answer:'. It should reproduce the logged read.
- soft  : SOFT before the close. gpt-oss has no published sentence and gets Qwen's.
- finish: on a subsample, the thought continued for up to another cap, then closed and read.
Records ('read', 'finish', and per run the 'reference': the logged wall-bump mass of the steps
the model finished itself) are appended to data/diag/soft_stop_<model>_2026-10-30.jsonl. The
sample is drawn once and kept in ..._plan_2026-10-30.json, so a requeued job redoes only what is
missing. The job yields to the 8-GPU cap: when Adam's other running jobs (any project) hold 8
GPUs, it starts nothing new and stops.

    python sbatch/diag_soft_stop.py qwen3-8b 'qwen3-8b__thinking__*' 300 99
    python sbatch/diag_soft_stop.py gpt-oss-120b 'gpt-oss-120b__high__*' 300 100
    python sbatch/diag_soft_stop.py qwen3-8b --summary
"""
# %%
import asyncio
import json
import os
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np

from abcdbench import prompts
from abcdbench.config import load
from abcdbench.maze import move
from abcdbench.runner import Run, read_attempts

SOFT = ("\n\nConsidering the limited time by the user, I have to give the solution based on the "
        "thinking directly now.\n")
CAP = 8                                      # GPUs across all of Adam's jobs (courtesy rule)
ACTIVE = 6                                   # steps in flight
SEED = 20261030
OUT = 'data/diag/soft_stop_{key}_2026-10-30{suffix}'


def over_cap():
    """True when Adam's other running jobs hold CAP GPUs, so this one would make CAP + 1."""
    out = subprocess.run(['squeue', '-u', 'aharris', '-h', '-t', 'R', '-o', '%i %b'],
                         capture_output=True, text=True).stdout.split('\n')
    held = 0
    for line in out:
        job, _, gres = line.strip().partition(' ')
        if 'gpu' in gres and job != os.environ.get('SLURM_JOB_ID'):
            held += int(gres.rsplit(':', 1)[1])
    return held >= CAP


def bump(probs, node):
    """Probability on the letters that leave `node` where it is: the outer wall."""
    if probs is None:
        return None
    return float(sum(p for a, p in probs.items() if move(node, a) == node))


def top(probs):
    return None if probs is None else max(probs, key=probs.get)


def thought_ids(backend, text):
    """The logged thought, re-encoded. vLLM's text drops gpt-oss's special tokens: its thought
    opens 'analysis...' for '<|channel|>analysis<|message|>...'."""
    if backend.model.get('harmony'):
        assert text.startswith('analysis'), text[:40]
        return (backend.encode('<|channel|>analysis<|message|>')
                + backend.encode(text[len('analysis'):]))
    return backend.encode(text)


def draw(cells, n_sample, n_finish):
    """An equal share of `n_sample` capped steps per cell, the first `n_finish` (shared alike)
    also continued: [cell, run folder, session, step, finish]."""
    rng, plan = np.random.default_rng(SEED), []
    for cell in cells:
        keys = [(str(run), r['session'], r['step']) for run in sorted(cell.glob('run*'))
                for r in read_attempts(run) if r['type'] == 'step' and r['truncated']]
        for i, j in enumerate(rng.permutation(len(keys))[:n_sample // len(cells)]):
            plan.append([cell.name, *keys[j], i < n_finish // len(cells)])
    return plan


def rebuild(run_dir, wanted, backend, cfg):
    """The requests of the steps of `run_dir` in `wanted`, rebuilt as the runner built them:
    [(record, prompt ids, cell before the move)]; and the logged wall-bump mass of every step the
    model finished itself (the reference)."""
    records = read_attempts(Path(run_dir))
    spec = records[0]['spec']
    run = Run(spec, backend, cfg, tempfile.mkdtemp())
    p, mode, fmt = run.p, spec['mode'], spec['fmt']
    assert run.restate, 'Stage 2 runs under config v3'
    run.context = list(run.template.prefix) + run.template.encode(
        prompts.intro(spec['hint'], fmt, p['n_steps'], p['n_sessions']) + '\n\n')
    rules = {r['session']: r for r in records if r['type'] == 'probe' and r['kind'] == 'rule'}
    steps = sorted((r for r in records if r['type'] == 'step'),
                   key=lambda r: (r['session'], r['step']))
    items, finished, k, env = [], [], 0, None
    for r in steps:
        if r['session'] != k:
            if k and spec['arm'] == 'hypothesis':
                run.hypothesis = rules[k]['report']
            k = r['session']
            env = run.begin_session(k)
        here = run.node
        if (r['session'], r['step']) in wanted:
            ids = run.template.ids(run.context, prompts.instruction(mode, run.here()))
            assert len(ids) == r['prompt_len'], (run_dir, r['session'], r['step'])
            items.append((r, ids, here))
        elif not r['truncated'] and r['probs']:
            finished.append(bump(r['probs'], here))
        node, reward = run.move(env, r['action'])
        assert (node, reward) == (r['node'], r['reward']), (run_dir, r['session'], r['step'])
        run.node = node
        run.add(prompts.step_line(r['step'], r['action'], reward, node, fmt))
    return mode, items, finished


async def go(backend, cfg, todo, path):
    from abcdbench.backend import Reply
    _, close = backend.think_markers()
    cue, soft = backend.encode(prompts.ANSWER_CUE), backend.encode(SOFT)
    gate, halted = asyncio.Semaphore(ACTIVE), [False]

    def write(record):
        with open(path, 'a') as f:
            f.write(json.dumps(record) + '\n')

    async def read(ids):
        return (await backend.read_letters(ids))[0]

    async def one(kind, mode, cell, run_dir, r, ids, here):
        async with gate:
            if halted[0] or over_cap():
                halted[0] = True
                return
            base = list(ids) + thought_ids(backend, r['thought'])
            out = {'type': kind, 'cell': cell, 'run': run_dir, 'session': r['session'],
                   'step': r['step'], 'node': here}
            if kind == 'read':
                bare, soft_ = await read(base + close + cue), await read(base + soft + close + cue)
                out.update(prompt_len=len(ids), n_reasoning=r['n_reasoning'],
                           reencoded=len(base) - len(ids), logged=bump(r['probs'], here),
                           logged_top=top(r['probs']), bare=bump(bare, here),
                           bare_top=top(bare), soft=bump(soft_, here), soft_top=top(soft_),
                           bare_probs=bare, soft_probs=soft_,
                           diff=(max(abs(bare[a] - r['probs'][a]) for a in bare)
                                 if bare and r['probs'] else None))
            else:
                reply = Reply(prompt_len=len(base))
                rng = np.random.default_rng([SEED, r['session'], r['step']])
                ids_c = await backend.think(mode, base, rng, reply)
                c = await read(ids_c + cue)
                out.update(finish=bump(c, here), finish_top=top(c), finish_probs=c,
                           finished=not reply.truncated, more=reply.n_reasoning,
                           window_clip=reply.extra.get('window_clip'))
            write(out)

    # reads first for every step, so a halt leaves the main comparison whole
    for kind in ('read', 'finish'):
        jobs = []
        for (cell, run_dir), wanted in todo[kind].items():
            if halted[0]:
                break
            mode, items, finished = rebuild(run_dir, set(wanted), backend, cfg)
            if kind == 'read':
                write({'type': 'reference', 'cell': cell, 'run': run_dir, 'n': len(finished),
                       'bump': float(np.mean(finished)) if finished else None})
            jobs += [one(kind, mode, cell, run_dir, r, ids, here) for r, ids, here in items]
        await asyncio.gather(*jobs)
    return halted[0]


def summary(path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    reads = {(r['cell'], r['run'], r['session'], r['step']): r for r in rows if r['type'] == 'read'}
    fins = {(r['cell'], r['run'], r['session'], r['step']): r for r in rows
            if r['type'] == 'finish'}
    refs = {(r['cell'], r['run']): r for r in rows if r['type'] == 'reference'}
    m = lambda xs: float(np.mean(xs)) if xs else float('nan')                # noqa: E731
    print('| cell | capped steps read | wall-bump mass: logged / bare / soft | finished steps, '
          'logged | bare reproduces the log: same top letter, max prob diff | re-encoded = '
          'logged length |')
    print('|---|---|---|---|---|---|')
    for cell in sorted({k[0] for k in reads}):
        rs = [r for k, r in reads.items() if k[0] == cell]
        ref = [x for k, x in refs.items() if k[0] == cell and x['bump'] is not None]
        ref_mass = sum(x['bump'] * x['n'] for x in ref) / max(1, sum(x['n'] for x in ref))
        print(f"| {cell} | {len(rs)} | {m([r['logged'] for r in rs]):.3f} / "
              f"{m([r['bare'] for r in rs if r['bare'] is not None]):.3f} / "
              f"{m([r['soft'] for r in rs if r['soft'] is not None]):.3f} | {ref_mass:.3f} | "
              f"{m([r['bare_top'] == r['logged_top'] for r in rs]):.2f}, "
              f"{np.median([r['diff'] for r in rs if r['diff'] is not None]):.3f} median | "
              f"{m([r['reencoded'] == r['n_reasoning'] for r in rs]):.2f} |")
    if fins:
        print('\n| cell | continued | finished within another cap | wall-bump mass: bare / soft / '
              'finish | top letter as the finished thought\'s: bare / soft |')
        print('|---|---|---|---|---|')
        for cell in sorted({k[0] for k in fins}):
            ks = [k for k in fins if k[0] == cell and k in reads]
            f, r = [fins[k] for k in ks], [reads[k] for k in ks]
            print(f"| {cell} | {len(ks)} | {m([x['finished'] for x in f]):.2f} | "
                  f"{m([x['bare'] for x in r if x['bare'] is not None]):.3f} / "
                  f"{m([x['soft'] for x in r if x['soft'] is not None]):.3f} / "
                  f"{m([x['finish'] for x in f if x['finish'] is not None]):.3f} | "
                  f"{m([a['bare_top'] == b['finish_top'] for a, b in zip(r, f)]):.2f} / "
                  f"{m([a['soft_top'] == b['finish_top'] for a, b in zip(r, f)]):.2f} |")


def main(key, pattern, n_sample, n_finish):
    cfg = load()
    path = Path(OUT.format(key=key, suffix='.jsonl'))
    plan_path = Path(OUT.format(key=key, suffix='_plan.json'))
    if not plan_path.exists():
        cells = sorted(Path('data/stage2').glob(pattern))
        plan_path.write_text(json.dumps(draw(cells, n_sample, n_finish)))
    plan = json.loads(plan_path.read_text())
    done = defaultdict(set)
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r['type'] in ('read', 'finish'):
                done[r['type']].add((r['run'], r['session'], r['step']))
    todo = {'read': defaultdict(list), 'finish': defaultdict(list)}
    for cell, run_dir, s, t, finish in plan:
        for kind in ('read', 'finish') if finish else ('read',):
            if (run_dir, s, t) not in done[kind]:
                todo[kind][cell, run_dir].append((s, t))
    print(f"{key}: {len(plan)} capped steps planned; to read {sum(map(len, todo['read'].values()))},"
          f" to continue {sum(map(len, todo['finish'].values()))}", flush=True)
    if over_cap():
        print(f'other jobs hold {CAP} GPUs: not starting')
        return
    from abcdbench.backend import VllmBackend
    backend = VllmBackend(cfg['models'][key], cfg)
    halted = asyncio.run(go(backend, cfg, todo, path))
    backend.shutdown()
    print(f'halted: other jobs reached {CAP} GPUs' if halted else 'done', flush=True)
    summary(path)


if __name__ == '__main__':
    if '--summary' in sys.argv:
        summary(OUT.format(key=sys.argv[1], suffix='.jsonl'))
    else:
        main(sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
