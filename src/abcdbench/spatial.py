# -*- coding: utf-8 -*-
"""
@author: aharris

Stage 1, the spatial test: can each model navigate the 3x3 grid at all, and under which way of
showing location? Here the goal is shown; in the ABCD task it never is.

- open   : one reply, the whole route. Success = it ends on the goal in exactly dist(start, goal)
           moves, with no bumps or detours. A reply cut at its cap is no route ('answer_cut').
- closed : step by step with the goal shown ('G' in grid drawings), on the same transcript
           mechanics as the task. Success = the goal reached in exactly dist moves; at most
           2 * dist + 4 steps.
- told   : 4 goals and their order are listed in the intro; the model must track which is next
           and is rewarded as in the task. Scored per leg (shortest or not) and in laps.
- deep   : the closed loop after a scripted full ABCD run (20 sessions x 75 steps) in the context.
           'deep<N>' (e.g. deep150, 2026-12-18) plays the same check after 20 sessions x N steps,
           the depth of longer-session runs; written and keyed as its own form, scored as deep.

All 72 ordered (start, goal) pairs, `repeats` times each; told loops are drawn from the 756 loops.
Every request is seeded from its trial key and step (sha256), so resumed jobs reuse the seeds.
Results append to one JSONL per model, mode, format and form. Every record carries the prompt
hash, the parser version and the hash of the settings the test depends on (generation, spatial,
the model's serving entries); a resumed job skips written keys and refuses a file written under
other hashes or another parser.
Closed-loop records keep each step's readout ('reads': 4-way probabilities, off-format mass,
letter position, reasoning length, the reply or answer text).
"""
# %%
import argparse
import asyncio
import hashlib
import json
import re
from pathlib import Path

import numpy as np

from abcdbench import prompts
from abcdbench.formats import FORMATS, PARSER, name, parse_moves, where
from abcdbench.loops import draw_run
from abcdbench.maze import NODES, dist, move
from abcdbench.task import Session, reward_steps

PAIRS = [(a, b) for a in NODES for b in NODES if a != b]


def stable_rng(*keys):
    digest = hashlib.sha256('|'.join(map(str, keys)).encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], 'little'))


async def open_loop(backend, mode, fmt, start, goal, key):
    template = backend.template(mode)
    text = (prompts.spatial_intro(fmt) + '\n\n' + prompts.SPATIAL['open'].format(
        start=where(fmt, start, goal), goal=name(fmt, goal)) +
        prompts.SPATIAL['open_endings'][prompts.text_mode(mode)])
    reply = await backend.ask(mode, template.ids(list(template.prefix), text), 'route',
                              stable_rng(*key))
    cut = reply.extra.get('answer_cut', False)
    moves = None if cut else parse_moves(reply.text)     # a route cut at its cap is no answer
    return {'moves': moves, 'text': reply.text, **route_score(start, goal, moves),
            'n_reasoning': reply.n_reasoning, 'truncated': reply.truncated, 'answer_cut': cut,
            'cued': reply.extra.get('cued', False), 'thought': reply.extra.get('thought')}


def route_score(start, goal, moves):
    """A written route succeeds if it reaches the goal in the fewest moves, revisiting nothing."""
    path = [start]
    for m in moves or []:
        path.append(move(path[-1], m))
    success = bool(moves) and path[-1] == goal and len(moves) == dist(start, goal) and \
        len(set(path)) == len(path)
    return {'end': path[-1], 'success': success}


async def walk(backend, mode, fmt, intro, session, n_steps, key, show_goal, done, before=None,
               restate=False):
    """Closed-loop play on one transcript; stops early when done(path). `before` = ids of a long
    history placed ahead of the intro (deep-context check). `restate`: the current cell restated
    above each step's instruction (prompts.RESTATE). Returns the log."""
    template = backend.template(mode)
    shown = (lambda: session.goal) if show_goal else (lambda: None)
    context = list(before) if before is not None else list(template.prefix)
    context += template.encode(
        intro + '\n\n' + prompts.SPATIAL['start'].format(where=where(fmt, session.node, shown()))
        + '\n')
    path, actions, n_reasoning, reads = [session.node], [], 0, []
    for t in range(1, n_steps + 1):
        here = where(fmt, session.node, shown()) if restate else None
        ids = template.ids(context, prompts.instruction(mode, here))
        reply = await backend.act(mode, ids, stable_rng(*key, t))
        node, reward = (session.node, 0) if reply.action is None else session.step(reply.action)
        path.append(node)
        actions.append(reply.action)
        n_reasoning += reply.n_reasoning
        reads.append({'probs': reply.probs, 'off_format': reply.off_format,
                      'letter_pos': reply.extra.get('letter_pos'),
                      'n_reasoning': reply.n_reasoning, 'truncated': reply.truncated,
                      'text': reply.text or reply.extra.get('answer_text'),
                      'thought': reply.extra.get('thought')})
        context += template.encode(prompts.step_line(t, reply.action, reward, node, fmt,
                                                     shown()) + '\n')
        if done(path):
            break
    return {'path': path, 'actions': actions, 'n_reasoning': n_reasoning,
            'invalid': sum(a is None for a in actions), 'reads': reads}


async def closed_loop(backend, mode, fmt, start, goal, key, restate=False):
    intro = prompts.spatial_intro(fmt) + '\n\n' + prompts.SPATIAL['closed'].format(
        goal=name(fmt, goal))
    log = await walk(backend, mode, fmt, intro, Session((goal,), start), 2 * dist(start, goal) + 4,
                     key, show_goal=True, done=lambda path: path[-1] == goal, restate=restate)
    path = log['path']
    steps = path.index(goal) if goal in path else None
    log['success'] = steps == dist(start, goal)
    log['steps'] = steps
    return log


def scripted_history(fmt, hint='H1', seed=0, n_sessions=20, n_steps=75):
    """Transcript text of a rule-knowing synthetic agent playing a full ABCD run, exactly as a
    model would see its own history (intro, session headers, step lines)."""
    from abcdbench.agents import RuleKnower
    rng = np.random.default_rng(seed)
    parts = [prompts.intro(hint, fmt, n_steps, n_sessions) + '\n\n']
    for k, task in enumerate(draw_run(rng, n_sessions), start=1):
        agent, session, reward = RuleKnower(rng), Session(task['goals'], task['start']), 0
        agent.begin(task['start'], task['goals'])
        parts.append(prompts.session_line(k, task['start'], fmt, n_sessions) + '\n')
        for t in range(1, n_steps + 1):
            action = agent.act(session.node, reward)
            node, reward = session.step(action)
            parts.append(prompts.step_line(t, action, reward, node, fmt) + '\n')
    return ''.join(parts)


_HISTORY = {}


async def deep_closed_loop(backend, mode, fmt, start, goal, key, restate=False, n_steps=75):
    """Closed loop after a full scripted ABCD run of 20 sessions x n_steps: does navigation
    survive the depth real runs reach (26-41k tokens at 75 steps, 66-73k at 150)? Thinking caps
    are clipped to the room left."""
    template = backend.template(mode)
    if (mode, fmt, n_steps) not in _HISTORY:
        _HISTORY[(mode, fmt, n_steps)] = list(template.prefix) + template.encode(
            scripted_history(fmt, n_steps=n_steps))
    before = _HISTORY[(mode, fmt, n_steps)]
    intro = prompts.SPATIAL['deep'].format(goal=name(fmt, goal))
    intro += prompts.SPATIAL['grid_goal'] if fmt == 'grid' else ''
    log = await walk(backend, mode, fmt, intro,
                     Session((goal,), start), 2 * dist(start, goal) + 4, key, show_goal=True,
                     done=lambda path: path[-1] == goal, before=before, restate=restate)
    path = log['path']
    steps = path.index(goal) if goal in path else None
    log.update(success=steps == dist(start, goal), steps=steps, depth=len(before))
    return log


async def told_loop(backend, mode, fmt, goals, start, laps, key, restate=False):
    cells = ', then '.join(name(fmt, g) for g in goals)
    intro = prompts.spatial_intro(fmt) + '\n\n' + prompts.SPATIAL['told'].format(cells=cells)
    shortest = dist(start, goals[0]) + laps * sum(dist(goals[i], goals[(i + 1) % 4])
                                                  for i in range(4))
    n_rewards = 1 + 4 * laps
    log = await walk(backend, mode, fmt, intro, Session(goals, start), 2 * shortest + 8, key,
                     show_goal=False, restate=restate,
                     done=lambda path: len(reward_steps(goals, path)) >= n_rewards)
    legs, t0, origin = [], 0, start
    for t, _ in reward_steps(goals, log['path'])[:n_rewards]:
        legs.append(t - t0 == dist(origin, log['path'][t]))
        t0, origin = t, log['path'][t]
    log.update(goals=list(goals), legs_shortest=legs, laps=max(0, (len(legs) - 1) // 4))
    return log


def trials(model, mode, fmt, form, repeats, n_loops, laps, restate=False):
    """(key, coroutine factory) for every trial of one model, mode, format and form. A '-yarn'
    form is its base form served with YaRN, keyed apart: one repeat of each pair, as for the
    deep check."""
    yarn, form_ = form.endswith('-yarn'), form.removesuffix('-yarn')
    deeper = re.fullmatch(r'deep(\d+)', form_)                     # deep150: 20 x 150 history
    if form_ in ('open', 'closed', 'deep') or deeper:
        fn = deep_closed_loop if deeper else {'open': open_loop, 'deep': deep_closed_loop}.get(
            form_, closed_loop)
        kw = {} if form_ == 'open' else {'restate': restate}      # a route has no per-step prompt
        if deeper:
            kw['n_steps'] = int(deeper[1])
        for r in range(1 if (form_ == 'deep' or deeper or yarn) else repeats):
            for a, b in PAIRS:
                key = (model, mode, fmt, form, a, b, r)
                yield key, (lambda b_, k=key, a=a, b=b: fn(b_, mode, fmt, a, b, k, **kw))
    else:
        for i, task in enumerate(draw_run(stable_rng('told-v1'), n_loops)):    # same for all
            key = (model, mode, fmt, form, i)
            yield key, (lambda b_, k=key, t=task: told_loop(b_, mode, fmt, t['goals'],
                                                            t['start'], laps, k, restate))


def read_records(path):
    """The records of one output file; a line torn by a kill is skipped (its trial is redone)."""
    records = []
    for line in Path(path).read_text().splitlines():
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return records


def read_written(path, stamp):
    """Keys already written to one output file. Records written under other prompts or another
    config stop the job."""
    if not path.exists():
        return set()
    if path.read_text()[-1:] not in ('', '\n'):
        with open(path, 'a') as f:                    # close a torn last line before appending
            f.write('\n')
    written = set()
    for record in read_records(path):
        assert all(record.get(k) == v for k, v in stamp.items()), \
            f'{path} was written under other prompts or settings: use a new --out'
        written.add(tuple(record['key']))
    return written


async def run_spatial(backend, model, modes, formats, forms, out, repeats=2, n_loops=20, laps=2,
                      max_active=64, run_hash=None, config_hash=None, restate=False):
    """One mode at a time, at most max_active trials at once (an int, or a dict by mode: thinking
    trials hold up to the thinking cap in KV each). `forms`: a list for every mode, or a dict by
    mode. run_hash: the settings this test depends on (checked on resume); config_hash: the whole
    config files (provenance only). restate: the RESTATE prompt variant, stamped with its own
    prompt hash."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    stamp = {'prompt_hash': prompts.prompt_hash(restate), 'run_hash': run_hash, 'parser': PARSER}

    async def one(gate, path, key, make):
        async with gate:
            record = {'key': list(key), **stamp, 'config_hash': config_hash,
                      **(await make(backend))}
        with open(path, 'a') as f:
            f.write(json.dumps(record) + '\n')

    n = 0
    for mode in modes:
        gate = asyncio.Semaphore(max_active[mode] if isinstance(max_active, dict) else max_active)
        jobs = []
        for fmt in formats:
            for form in (forms[mode] if isinstance(forms, dict) else forms):
                path = out / f'{model}__{mode}__{fmt}__{form}.jsonl'
                written = read_written(path, stamp)
                jobs += [one(gate, path, key, make)
                         for key, make in trials(model, mode, fmt, form, repeats, n_loops, laps,
                                                 restate)
                         if tuple(key) not in written]
        await asyncio.gather(*jobs)
        n += len(jobs)
    return n


def main():
    from abcdbench.backend import VllmBackend
    from abcdbench.config import load, served, settings_hash

    ap = argparse.ArgumentParser(description='Stage 1 spatial test for one model.')
    ap.add_argument('--model', required=True)
    ap.add_argument('--modes', default=None, help="default: all of the model's modes")
    ap.add_argument('--formats', default='grid,rowcol,numbered,natural')
    ap.add_argument('--forms', default='open,closed,told')
    ap.add_argument('--plan', default=None,
                    help="forms by mode, in place of --modes/--forms: cot=open,closed,told/action=open "
                         "('/' between modes: the job's sh wrap would split on ';')")
    ap.add_argument('--out', default='data/spatial')
    ap.add_argument('--yarn', action='store_true',
                    help="Qwen only: serve with YaRN; each of --forms (closed, deep, told) is "
                         "written as '<form>-yarn'. Default form: closed")
    ap.add_argument('--yarn_factor', type=float, default=0,
                    help="with --yarn: override the model's yarn_factor; serves at 32,768 x "
                         "factor, which keys run_hash apart; needs its own --out")
    ap.add_argument('--restate', action='store_true',
                    help="restate the current cell above each step's instruction (prompts.RESTATE); "
                         "needs its own --out")
    ap.add_argument('--uncapped', action='store_true',
                    help="no thinking cap, probes included (2026-12-21, new-model arm): a thought "
                         "ends itself or at the window; keys run_hash apart; needs --max_active "
                         "and its own --out")
    ap.add_argument('--max_active', type=int, default=0,
                    help="trials at once per mode (default: from KV capacity and the cap)")
    ap.add_argument('--max_model_len', type=int, default=0,
                    help="override the model's serving window (in served(): keys run_hash apart)")
    ap.add_argument('--repeats', type=int, default=0, help='override (smoke)')
    ap.add_argument('--loops', type=int, default=0, help='told loops, override (smoke)')
    a = ap.parse_args()

    cfg = load()
    model = cfg['models'][a.model]
    if a.uncapped:
        assert a.max_active, "--uncapped needs --max_active: no cap to project a trial's KV from"
        cfg['generation']['thinking_cap'] = None          # in run_hash via cfg['generation']
        cfg['hash'] += '-uncapped'
    if a.max_model_len:
        model['max_model_len'] = a.max_model_len
    if a.yarn:
        # the default --forms keeps its old meaning: the short closed loop only
        forms_ = ['closed'] if a.forms == ap.get_default('forms') else a.forms.split(',')
        assert set(forms_) <= {'closed', 'deep', 'told'}, forms_
        a.forms = ','.join(f'{f}-yarn' for f in forms_)
    if a.yarn_factor:
        from abcdbench.backend import YARN_ORIGINAL
        assert a.yarn, '--yarn_factor needs --yarn'
        model['yarn_factor'] = a.yarn_factor
        model['max_model_len'] = int(YARN_ORIGINAL * a.yarn_factor)   # in served(): run_hash
        print(f'YaRN x{a.yarn_factor:g}, window {model["max_model_len"]}', flush=True)
    sp = cfg['spatial']
    sp['repeats'] = a.repeats or sp['repeats']
    sp['told_loop']['n_loops'] = a.loops or sp['told_loop']['n_loops']
    formats = [f for f in a.formats.split(',') if f in model.get('formats', FORMATS)]
    backend = VllmBackend(model, cfg, yarn=a.yarn)
    if a.plan:
        forms = {m: f.split(',') for m, f in (item.split('=') for item in a.plan.split('/'))}
        modes = list(forms)
    else:
        modes = a.modes.split(',') if a.modes else model['modes']
        forms = a.forms.split(',')
    # thinking and CoT trials may each hold their whole cap in KV: cap them by capacity, like the
    # runner (CoT at 2,048 since config v2)
    capacity = backend.kv_capacity_tokens()
    gen = cfg['generation']
    reasoning = {m: gen['thinking_cap'] if backend.thinks(m) else gen['cot_cap'] if m == 'cot'
                 else 0 for m in modes}
    max_active = {m: a.max_active or (max(8, min(64, int(cfg['serving']['kv_fraction'] * capacity //
                                                         ((reasoning[m] or 0) + 2048))))
                                      if capacity else 64) for m in modes}
    print(f'KV capacity {capacity} tokens; at most {max_active} trials at once', flush=True)
    try:
        n = asyncio.run(run_spatial(backend, a.model, modes, formats, forms,
                                    a.out, sp['repeats'], sp['told_loop']['n_loops'],
                                    sp['told_loop']['laps'], max_active=max_active,
                                    run_hash=settings_hash(cfg['generation'], sp, served(model)),
                                    config_hash=cfg['hash'], restate=a.restate))
        print(f'{n} trials written', flush=True)
    finally:
        backend.shutdown()


if __name__ == '__main__':
    main()
