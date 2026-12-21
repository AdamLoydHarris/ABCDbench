# -*- coding: utf-8 -*-
"""
@author: aharris

Natural thinking length diagnostic, before uncapped runs. Stage 2's thinking cells were cut at a
per-move cap: gpt-oss high on 95-100% of moves, Qwen3-8B (16,384) late in its runs where the window
shrank the budget. Here logged requests are rebuilt exactly (the runner's Run methods, as in
diag_soft_stop.py; prompt_len is asserted) and answered again through the runner's own path
(`backend.act` for a move, `backend.ask` for a rule report) with no thinking cap: a thought ends
itself or at the window (max_model_len 131,072). Each thinks fresh from the prompt, seeded.

Per call: thought length, finished or window hit, seconds, the move's wall-bump mass and top
letter (against the logged read after the cut), or the rule report (against the logged one).
The sample (a stratum = cell x block of 5 sessions; `moves` moves and `rules` rule reports per
stratum, drawn among every move or report, cut or not) is drawn once into ..._plan.json, so a
requeued job redoes only what is missing; strata are interleaved, so a halt leaves them even.
The job yields to the 8-GPU cap (diag_soft_stop.over_cap).

    python sbatch/diag_natural_length.py gpt-oss-120b data/stage2 'gpt-oss-120b__high__*' --runs 0-4 --moves 12 --rules 3 --active 4
    python sbatch/diag_natural_length.py qwen3-8b data/stage2_cap16k 'qwen3-8b__thinking__H1__*,qwen3-8b__thinking__H3__*' --sessions 16-20 --moves 30 --rules 0 --yarn --active 6
    python sbatch/diag_natural_length.py qwen3-8b data/stage2_cap16k 'qwen3-8b__thinking__H1__*,qwen3-8b__thinking__H3__*' --sessions 16-20 --moves 30 --rules 0 --yarn --yarn_factor 2 --active 6
    python sbatch/diag_natural_length.py gpt-oss-120b --summary

New-model arm (2026-12-21): --as_mode replays another model's logged runs (same moves, positions,
rewards and hypothesis lines) through this model's own template in that mode; prompt lengths then
differ by tokenizer, so only the replayed moves are asserted. Files keyed '<model>-<mode>'.
    python sbatch/diag_natural_length.py qwen3.6-27b data/stage2_uncapped 'gpt-oss-120b__high__H1__rowcol,gpt-oss-120b__high__H3__rowcol' --runs 0-4 --moves 6 --rules 2 --active 8 --as_mode thinking --window 262144 --date 2026-12-21
"""
# %%
import argparse
import asyncio
import json
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from abcdbench import prompts
from abcdbench.config import load
from abcdbench.runner import Run, read_attempts

sys.path.insert(0, str(Path(__file__).parent))
from diag_soft_stop import bump, over_cap, top                          # noqa: E402

SEED = 20261109
WINDOW = 131072
OUT = 'data/diag/natural_length_{key}_2026-11-09{suffix}'


def block(session):
    return (session - 1) // 5


def draw(root, patterns, runs, sessions, n_moves, n_rules):
    """[cell, run folder, kind, session, step, i]: i-th draw of its stratum (cell x block)."""
    rng, plan = np.random.default_rng(SEED), []
    cells = sorted({c for p in patterns.split(',') for c in Path(root).glob(p)})
    for cell in cells:
        keys = defaultdict(list)
        for run in sorted(cell.glob('run*')):
            if int(run.name[3:]) not in runs:
                continue
            for r in read_attempts(run):
                if r['type'] == 'step' and r['session'] in sessions:
                    keys['move', block(r['session'])].append((str(run), r['session'], r['step']))
                elif r['type'] == 'probe' and r['kind'] == 'rule' and r['session'] in sessions:
                    keys['rule', block(r['session'])].append((str(run), r['session'], r['step']))
        for (kind, b), found in sorted(keys.items()):
            n = n_moves if kind == 'move' else n_rules
            for i, j in enumerate(rng.permutation(len(found))[:n]):
                plan.append([cell.name, *found[j][:1], kind, *found[j][1:], i])
    return sorted(plan, key=lambda x: (x[5], x[0], x[3]))     # interleave strata by draw index


def rebuild(run_dir, wanted, backend, cfg, as_=None):
    """The requests of `wanted` {(kind, session, step)} in `run_dir`, rebuilt as the runner built
    them: [(kind, logged record, prompt ids, cell before the move or at session end)].
    as_ = (model, mode): rebuilt through another model's template in its mode (a replay)."""
    records = read_attempts(Path(run_dir))
    spec = records[0]['spec']
    exact = as_ is None
    if not exact:
        spec = dict(spec, model=as_[0], mode=as_[1])
    run = Run(spec, backend, cfg, tempfile.mkdtemp())
    p, mode, fmt = run.p, spec['mode'], spec['fmt']
    assert run.restate, 'Stage 2 runs under config v3'
    run.context = list(run.template.prefix) + run.template.encode(
        prompts.intro(spec['hint'], fmt, p['n_steps'], p['n_sessions']) + '\n\n')
    rules = {r['session']: r for r in records if r['type'] == 'probe' and r['kind'] == 'rule'}
    steps = sorted((r for r in records if r['type'] == 'step'),
                   key=lambda r: (r['session'], r['step']))
    items, k, env = [], 0, None

    def end(k):
        if ('rule', k, rules[k]['step']) in wanted:
            ids = run.template.ids(run.context, prompts.probe('rule', mode, run.here()))
            assert not exact or len(ids) == rules[k]['prompt_len'], (run_dir, k, 'rule')
            items.append(('rule', rules[k], ids, run.node))
        if spec['arm'] == 'hypothesis':
            run.hypothesis = rules[k]['report']

    for r in steps:
        if r['session'] != k:
            if k:
                end(k)
            k = r['session']
            env = run.begin_session(k)
        if ('move', r['session'], r['step']) in wanted:
            ids = run.template.ids(run.context, prompts.instruction(mode, run.here()))
            assert not exact or len(ids) == r['prompt_len'], (run_dir, r['session'], r['step'])
            items.append(('move', r, ids, run.node))
        node, reward = run.move(env, r['action'])
        assert (node, reward) == (r['node'], r['reward']), (run_dir, r['session'], r['step'])
        run.node = node
        run.add(prompts.step_line(r['step'], r['action'], reward, node, fmt))
    if k in rules:
        end(k)
    return mode, items


async def go(backend, cfg, todo, path, active, as_=None):
    gate, halted = asyncio.Semaphore(active), [False]

    def write(record):
        with open(path, 'a') as f:
            f.write(json.dumps(record) + '\n')

    async def one(kind, mode, cell, run_dir, r, ids, here):
        async with gate:
            if halted[0] or over_cap():
                halted[0] = True
                return
            rng = np.random.default_rng([SEED, r['session'], r['step'], kind == 'rule'])
            t0 = time.time()
            if kind == 'move':
                reply = await backend.act(mode, ids, rng)
            else:
                reply = await backend.ask(mode, ids, 'rule', rng)
            t1 = time.time()
            out = {'type': kind, 'cell': cell, 'run': run_dir, 'session': r['session'],
                   'step': r['step'], 'block': block(r['session']), 'node': here,
                   'prompt_len': len(ids), 'n_reasoning': reply.n_reasoning,
                   'window_hit': reply.truncated, 't0': t0, 't1': t1,
                   'logged_n': r['n_reasoning'], 'logged_cut': r['truncated'],
                   'thought': reply.extra.get('thought')}
            if kind == 'move':
                out.update(bump=bump(reply.probs, here), top=top(reply.probs), probs=reply.probs,
                           logged_bump=bump(r['probs'], here), logged_top=top(r['probs']))
            else:
                out.update(text=reply.text, logged_report=r.get('report'))
            write(out)

    draw_index = {(rd, kind, s, t): i for _, rd, kind, s, t, i in PLAN}
    jobs = []
    for (cell, run_dir), wanted in todo.items():
        mode, items = rebuild(run_dir, set(wanted), backend, cfg, as_)
        jobs += [(draw_index[run_dir, kind, r['session'], r['step']],
                  one(kind, mode, cell, run_dir, r, ids, here)) for kind, r, ids, here in items]
    # start in plan order (strata interleaved); asyncio.gather starts them in list order
    await asyncio.gather(*(c for _, c in sorted(jobs, key=lambda x: x[0])))
    return halted[0]


def summary(path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    m = lambda xs: float(np.mean(xs)) if len(xs) else float('nan')           # noqa: E731
    span = max(r['t1'] for r in rows) - min(r['t0'] for r in rows)
    print(f'{len(rows)} calls; {sum(r["n_reasoning"] for r in rows):,} thinking tokens in '
          f'{span / 3600:.2f} h of wall time (this attempt and earlier ones, gaps included)\n')
    print('| cell | kind | sessions | n | finished | tokens: median / mean / p90 / max | logged '
          'mean, cut | s per call, median | wall-bump mass: uncapped / logged | top letter = '
          'logged |')
    print('|---|---|---|---|---|---|---|---|---|---|')
    for key in sorted({(r['cell'], r['type'], r['block']) for r in rows}):
        rs = [r for r in rows if (r['cell'], r['type'], r['block']) == key]
        n = np.array([r['n_reasoning'] for r in rs])
        line = (f"| {key[0]} | {key[1]} | {5 * key[2] + 1}-{5 * key[2] + 5} | {len(rs)} | "
                f"{m([not r['window_hit'] for r in rs]):.2f} | {np.median(n):,.0f} / {n.mean():,.0f}"
                f" / {np.percentile(n, 90):,.0f} / {n.max():,} | {m([r['logged_n'] for r in rs]):,.0f}"
                f", {m([r['logged_cut'] for r in rs]):.2f} | "
                f"{np.median([r['t1'] - r['t0'] for r in rs]):.0f} | ")
        if key[1] == 'move':
            line += (f"{m([r['bump'] for r in rs if r['bump'] is not None]):.3f} / "
                     f"{m([r['logged_bump'] for r in rs if r['logged_bump'] is not None]):.3f} | "
                     f"{m([r['top'] == r['logged_top'] for r in rs]):.2f} |")
        else:
            line += '| |'
        print(line)


PLAN = []


def main():
    ap = argparse.ArgumentParser(description='Natural thinking length on rebuilt Stage 2 requests.')
    ap.add_argument('model')
    ap.add_argument('root', nargs='?')
    ap.add_argument('patterns', nargs='?', help="comma list of cell globs under root")
    ap.add_argument('--runs', default='0-9')
    ap.add_argument('--sessions', default='1-20')
    ap.add_argument('--moves', type=int, default=12, help='moves per stratum')
    ap.add_argument('--rules', type=int, default=3, help='rule reports per stratum')
    ap.add_argument('--active', type=int, default=4, help='calls in flight')
    ap.add_argument('--yarn', action='store_true', help="YaRN at the model's yarn_factor")
    ap.add_argument('--yarn_factor', type=float, default=0,
                    help="with --yarn: override the yarn_factor; the window "
                         "is then 32,768 x factor and the files are keyed '-yarn<factor>'")
    ap.add_argument('--as_mode', default=None,
                    help="replay the logged runs through this model's template in this mode")
    ap.add_argument('--window', type=int, default=WINDOW, help='max_model_len')
    ap.add_argument('--date', default='2026-11-09', help='date tag in the file names')
    ap.add_argument('--summary', action='store_true')
    a = ap.parse_args()
    assert a.yarn or not a.yarn_factor, '--yarn_factor needs --yarn'
    key = a.model + ('-yarn' if a.yarn else '') + (f'{a.yarn_factor:g}' if a.yarn_factor else '') + \
        (f'-{a.as_mode}' if a.as_mode else '')
    out = OUT.replace('2026-11-09', a.date)
    path = Path(out.format(key=key, suffix='.jsonl'))
    if a.summary:
        summary(path)
        return
    span = lambda s: range(int(s.split('-')[0]), int(s.split('-')[1]) + 1)  # noqa: E731
    plan_path = Path(out.format(key=key, suffix='_plan.json'))
    if not plan_path.exists():
        plan_path.write_text(json.dumps(draw(a.root, a.patterns, span(a.runs), span(a.sessions),
                                             a.moves, a.rules)))
    PLAN[:] = json.loads(plan_path.read_text())
    done = set()
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            done.add((r['run'], r['type'], r['session'], r['step']))
    todo = defaultdict(list)
    for cell, run_dir, kind, s, t, _ in PLAN:
        if (run_dir, kind, s, t) not in done:
            todo[cell, run_dir].append((kind, s, t))
    print(f'{key}: {len(PLAN)} calls planned, {sum(map(len, todo.values()))} to do', flush=True)
    if over_cap():
        print('other jobs hold 8 GPUs: not starting')
        return
    from abcdbench.backend import VllmBackend
    cfg = load()
    cfg['generation']['thinking_cap'] = None                          # uncapped: the point
    model = cfg['models'][a.model]
    model['max_model_len'] = a.window
    if a.yarn_factor:
        from abcdbench.backend import YARN_ORIGINAL
        model['yarn_factor'] = a.yarn_factor
        model['max_model_len'] = int(YARN_ORIGINAL * a.yarn_factor)
    backend = VllmBackend(model, cfg, yarn=a.yarn)
    print(f'window {backend.window}, KV capacity {backend.kv_capacity_tokens()} tokens', flush=True)
    halted = asyncio.run(go(backend, cfg, todo, path, a.active,
                            (a.model, a.as_mode) if a.as_mode else None))
    backend.shutdown()
    print('halted: other jobs reached 8 GPUs' if halted else 'done', flush=True)
    summary(path)


if __name__ == '__main__':
    main()
