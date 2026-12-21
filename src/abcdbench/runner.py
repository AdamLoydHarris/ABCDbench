# -*- coding: utf-8 -*-
"""
@author: aharris

One run = one context: n_sessions x n_steps of one model, mode, hint level, arm and format.

Logs: <out>/<cell>/run<i>/attempt_<k>.jsonl, append-only; a requeued job writes the next attempt
file beside the earlier ones (nothing is ever overwritten).
- 'header'      : spec, tasks (goals + starts), model revision, prompt and config hashes, and
                  n_sessions / n_steps (from 2026-12-18; earlier headers lack them: 20 x 75)
- 'probe'       : a forked question and its answer; written BEFORE the record that completes it
- 'step'        : one move; marks the step done
- 'session_end' : after the session-end probes; marks the session done
A resumed attempt replays the earlier ones (skipping torn lines and unfinished steps), rebuilds the
env, the transcript and the hypothesis, and checks every replayed node and reward against the log.

Every request is seeded by (run seed, session, step, kind), so seeds do not depend on resumes.
"""
# %%
import argparse
import asyncio
import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np

from abcdbench import prompts
from abcdbench.config import served, settings_hash
from abcdbench.formats import PARSER, last_line, parse_cell, where
from abcdbench.loops import draw_run
from abcdbench.task import Session

KINDS = {'act': 0, 'predict': 1, 'rule': 2, 'recall': 3}


def cell_name(spec):
    arm = '+hyp' if spec['arm'] == 'hypothesis' else ''
    return f"{spec['model']}__{spec['mode']}__{spec['hint']}{arm}__{spec['fmt']}"


def read_attempts(run_dir):
    """All records of earlier attempts, in order; torn lines are skipped."""
    records = []
    for path in sorted(run_dir.glob('attempt_*.jsonl'), key=lambda p: int(p.stem.split('_')[1])):
        for line in path.read_text().splitlines():
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records


class Run:
    def __init__(self, spec, backend, cfg, out):
        self.spec, self.backend, self.cfg = spec, backend, cfg
        self.p = cfg['protocol']
        self.dir = Path(out) / cell_name(spec) / f"run{spec['run']:02d}"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.template = backend.template(spec['mode'])
        # tasks are shared by every cell: run i means the same tasks for all models and modes
        taskset = cfg.get('taskset')
        if taskset is not None:
            self.tasks = [dict(t) for t in taskset['runs'][spec['run']][:self.p['n_sessions']]]
            self.taskset_hash = taskset['hash']
        else:                                            # tests only: a draw seeded by run index
            self.tasks = draw_run(np.random.default_rng(spec['run']), self.p['n_sessions'])
            self.taskset_hash = None
        model = cfg.get('models', {}).get(spec['model'], {})
        yarn = spec['fmt'] in model.get('yarn_formats', [])
        self.run_hash = settings_hash([self.p['n_sessions'], self.p['n_steps']],
                                      cfg.get('generation'), cfg.get('probes'), served(model),
                                      model.get('yarn_factor') if yarn else None, PARSER)
        self.lines, self.hypothesis = [], None
        self.restate, self.node = bool(self.p.get('restate')), None   # node: the agent's cell now

    # -- bookkeeping

    def rng(self, session, step, kind):
        return np.random.default_rng([self.spec['seed'], session, step, KINDS[kind]])

    def write(self, record):
        self.log.write(json.dumps(record) + '\n')
        self.log.flush()

    def here(self):
        """The current cell, restated above every question when protocol.restate is set."""
        return where(self.spec['fmt'], self.node) if self.restate else None

    def add(self, text):
        """One transcript line; it ends with its newline (see backend: segment-wise tokens)."""
        self.lines.append(text)
        self.context += self.template.encode(text + '\n')

    def header(self):
        return {'type': 'header', 'spec': self.spec, 'tasks': self.tasks,
                'backend': self.backend.name, 'revision': self.spec.get('revision'),
                'prompt_hash': prompts.prompt_hash(self.restate), 'config_hash': self.cfg['hash'],
                'run_hash': self.run_hash, 'taskset_hash': self.taskset_hash,
                'n_sessions': self.p['n_sessions'], 'n_steps': self.p['n_steps'],
                'prefix_ids': self.template.prefix, 'suffix_ids': self.template.suffix}

    # -- replay

    def replay(self, records):
        """Rebuild state from earlier attempts. Returns (session, step) to continue from."""
        steps = {(r['session'], r['step']): r for r in records if r['type'] == 'step'}
        ends = {r['session'] for r in records if r['type'] == 'session_end'}
        rules = {r['session']: r.get('report', r['text']) for r in records
                 if r['type'] == 'probe' and r['kind'] == 'rule'}
        for k in range(1, self.p['n_sessions'] + 1):
            env = self.begin_session(k)
            for t in range(1, self.p['n_steps'] + 1):
                if (k, t) not in steps:
                    return k, t, env
                r = steps[(k, t)]
                node, reward = self.move(env, r['action'])
                assert (node, reward) == (r['node'], r['reward']), f'replay mismatch at {k}/{t}'
                self.node = node
                self.add(prompts.step_line(t, r['action'], reward, node, self.spec['fmt']))
            if k not in ends:
                return k, self.p['n_steps'] + 1, env
            if self.spec['arm'] == 'hypothesis':
                self.hypothesis = rules[k]
        return self.p['n_sessions'] + 1, 1, None

    # -- the game

    def begin_session(self, k):
        task = self.tasks[k - 1]
        hyp = self.hypothesis if (self.spec['arm'] == 'hypothesis' and k > 1) else None
        self.add(prompts.session_line(k, task['start'], self.spec['fmt'], self.p['n_sessions'],
                                      hyp))
        self.node = task['start']
        return Session(task['goals'], task['start'])

    @staticmethod
    def move(env, action):
        if action is None:                       # no valid move: the step is spent in place
            return env.node, 0
        return env.step(action)

    async def ask(self, kind, k, t):
        mode = self.spec['mode']
        ids = self.template.ids(self.context, prompts.probe(kind, mode, self.here()))
        reply = await self.backend.ask(mode, ids, kind, self.rng(k, t, kind))
        record = {'type': 'probe', 'kind': kind, 'session': k, 'step': t, 'text': reply.text,
                  'n_reasoning': reply.n_reasoning, 'truncated': reply.truncated,
                  'prompt_len': reply.prompt_len, 'cached': reply.cached, **reply.extra}
        if kind == 'rule':
            record['report'] = self.report(reply.text)
        else:                                   # an answer cut at its cap names no cell
            record['cell'] = None if reply.extra.get('answer_cut') else \
                parse_cell(self.spec['fmt'], reply.text)
        self.write(record)
        return record

    def report(self, text):
        """The stated rule only: the final line in CoT (never the reasoning), the answer
        otherwise; clipped to report_cap tokens. The judge scores it; the history arm inserts it."""
        lines = [ln for ln in text.strip().splitlines() if last_line(ln)]    # skip '```', '---'
        stated = lines[-1] if (self.spec['mode'] == 'cot' and lines) else ' '.join(text.split())
        stated = re.sub(r'^[*_`"\'>\s]+|[*_`"\'\s]+$', '', stated)
        return self.template.clip(stated, self.cfg.get('generation', {}).get('report_cap', 128))

    async def play(self):
        records = read_attempts(self.dir)
        attempt = 1 + len(list(self.dir.glob('attempt_*.jsonl')))
        self.context = list(self.template.prefix) + self.template.encode(
            prompts.intro(self.spec['hint'], self.spec['fmt'], self.p['n_steps'],
                          self.p['n_sessions']) + '\n\n')
        with open(self.dir / f'attempt_{attempt}.jsonl', 'a') as self.log:
            if records:
                assert records[0]['prompt_hash'] == prompts.prompt_hash(self.restate), \
                    'prompts changed mid-run'
                assert records[0].get('run_hash') == self.run_hash, \
                    'run settings changed mid-run (session/step counts, generation, probes, model)'
                assert records[0].get('taskset_hash') == self.taskset_hash, 'task set changed mid-run'
                k0, t0, env = self.replay(records)
                self.write({'type': 'resume', 'session': k0, 'step': t0})
            else:
                self.write(self.header())
                k0, t0, env = 1, 1, None
            for k in range(k0, self.p['n_sessions'] + 1):
                if env is None:
                    env = self.begin_session(k)
                for t in range(t0, self.p['n_steps'] + 1):
                    await self.step(env, k, t)
                await self.end_session(k)
                env, t0 = None, 1
        return self.dir

    async def step(self, env, k, t):
        mode = self.spec['mode']
        ids = self.template.ids(self.context, prompts.instruction(mode, self.here()))
        reply = await self.backend.act(mode, ids, self.rng(k, t, 'act'))
        node, reward = self.move(env, reply.action)
        self.node = node
        self.add(prompts.step_line(t, reply.action, reward, node, self.spec['fmt']))
        if reward and self.cfg['probes']['predict_after_every_reward']:
            await self.ask('predict', k, t)
        self.write({'type': 'step', 'session': k, 'step': t, 'action': reply.action, 'node': node,
                    'reward': reward, 'goal_idx': env.goal_idx, 'probs': reply.probs,
                    'off_format': reply.off_format, 'n_reasoning': reply.n_reasoning,
                    'truncated': reply.truncated, 'prompt_len': reply.prompt_len,
                    'cached': reply.cached, 'text': reply.text or None, 'time': time.time(),
                    **reply.extra})

    async def end_session(self, k):
        t = self.p['n_steps']
        rule = await self.ask('rule', k, t) if self.cfg['probes']['rule_at_session_end'] else None
        if self.cfg['probes']['recall_at_session_end']:
            await self.ask('recall', k, t)
        if self.spec['arm'] == 'hypothesis':
            self.hypothesis = rule['report']
        digest = hashlib.sha256(np.asarray(self.context, dtype=np.int64).tobytes()).hexdigest()[:16]
        self.write({'type': 'session_end', 'session': k, 'context_len': len(self.context),
                    'context_hash': digest})


# %% a cell: many runs on one engine, capped by KV memory

def projected_tokens(template, spec, p, gen, thinks):
    """Upper estimate of one run's KV footprint at its end: transcript + the mode's reply budget
    (thinking cap, CoT cap, or none for action-only) + a probe's answer."""
    step = len(template.encode(prompts.step_line(75, 'N', 0, 5, spec['fmt']) + '\n'))
    header = len(template.encode(prompts.session_line(20, 5, spec['fmt']) + '\n'))
    intro = len(template.encode(prompts.intro(spec['hint'], spec['fmt']) + '\n\n'))
    hyp = 140 if spec['arm'] == 'hypothesis' else 0              # 128-token report + framing
    total = len(template.prefix) + intro + p['n_sessions'] * (header + hyp + p['n_steps'] * step)
    reply = gen['thinking_cap'] if thinks else gen['cot_cap'] if spec['mode'] == 'cot' else 0
    return total + reply + 512


async def run_cell(specs, backend, cfg, out, max_active):
    gate = asyncio.Semaphore(max_active)

    async def one(spec):
        async with gate:
            return await Run(spec, backend, cfg, out).play()
    return await asyncio.gather(*(one(s) for s in specs))


def run_specs(model_name, modes, cells, fmt, runs, revision):
    """One spec per mode x cell x run. `cells` = 'H1,H1+hyp,H3'; an entry may carry its own runs,
    'H1:3-3', in place of `runs` ('0-3', or '0' for one run), so one job can take an uneven share of a cell's runs.
    A spec's seed depends only on model, mode, cell, format and run."""
    specs = []
    for mode in modes.split(','):
        for entry in cells.split(','):
            cell, _, own = entry.partition(':')
            span = (own or runs).split('-')                  # '0-3', or one run: '0'
            lo, hi = int(span[0]), int(span[-1])
            hint, arm = cell.split('+')[0], 'hypothesis' if cell.endswith('+hyp') else 'plain'
            for i in range(lo, hi + 1):
                seed = int(hashlib.sha256(f'{model_name}|{mode}|{cell}|{fmt}|{i}'.encode())
                           .hexdigest()[:8], 16)
                specs.append({'model': model_name, 'mode': mode, 'hint': hint, 'arm': arm,
                              'fmt': fmt, 'run': i, 'seed': seed, 'revision': revision})
    return specs


def overrides(a, cfg):
    """Apply the command line's overrides to `cfg` in place and return the model's entry. Each
    one that changes what a run does is stamped into `config_hash` (and, through `generation`
    or the served settings, into `run_hash`), so a run never resumes under other settings and
    an override writes its own folder of runs."""
    if a.sessions:
        cfg['protocol']['n_sessions'] = a.sessions
        cfg['hash'] += f'-sessions{a.sessions}'
    if a.steps:
        cfg['protocol']['n_steps'] = a.steps
        cfg['hash'] += f'-steps{a.steps}'
    if a.thinking_cap:
        cfg['generation']['thinking_cap'] = a.thinking_cap
        cfg['hash'] += f'-cap{a.thinking_cap}'
    if a.uncapped:
        assert not a.thinking_cap, '--uncapped and --thinking_cap exclude each other'
        assert a.max_active, "--uncapped needs --max_active: no cap to project a run's KV from"
        cfg['generation']['thinking_cap'] = None
        cfg['hash'] += '-uncapped'
    model = cfg['models'][a.model]
    if a.yarn:
        # the same dict reaches the backend (rope) and Run (run_hash), so both see YaRN here
        assert model.get('yarn_factor'), f'{a.model} has no yarn_factor'
        model['yarn_formats'] = sorted(set(model.get('yarn_formats', [])) | {a.fmt})
        cfg['hash'] += '-yarn'
    if a.yarn_factor:
        # Run.run_hash carries the factor; config_hash appends e.g. '-yarn2'
        assert a.yarn, '--yarn_factor needs --yarn'
        model['yarn_factor'] = a.yarn_factor
        cfg['hash'] += f'{a.yarn_factor:g}'
    if a.max_model_len:
        model['max_model_len'] = a.max_model_len
    return model


def main():
    from abcdbench.backend import VllmBackend
    from abcdbench.config import load

    ap = argparse.ArgumentParser(description='Play ABCDbench runs of one model-mode pair.')
    ap.add_argument('--model', required=True)
    ap.add_argument('--modes', required=True, help="comma list; one engine serves them all")
    ap.add_argument('--cells', required=True,
                    help="comma list of hint[+hyp][:runs], e.g. 'H1,H1+hyp,H3' or 'H1+hyp,H1:3-3'")
    ap.add_argument('--fmt', required=True)
    ap.add_argument('--runs', default='0-19', help="e.g. '0-9', or '0' for one run")
    ap.add_argument('--sessions', type=int, default=0, help='override n_sessions (smoke tests)')
    ap.add_argument('--max_model_len', type=int, default=0, help='override (small smoke GPUs)')
    ap.add_argument('--steps', type=int, default=0,
                    help="override n_steps: smoke tests, or longer sessions (--steps 150, "
                         "2026-12-18); stamps '-steps<N>' into config_hash, needs its own --out")
    ap.add_argument('--thinking_cap', type=int, default=0, help='override (smoke: measure length)')
    ap.add_argument('--uncapped', action='store_true',
                    help='no thinking cap on moves or probes: a thought ends itself or at the '
                         'window; needs --max_active')
    ap.add_argument('--yarn', action='store_true',
                    help="enable YaRN at the model's yarn_factor in --fmt too; set --max_model_len "
                         "to match")
    ap.add_argument('--yarn_factor', type=float, default=0,
                    help="override the model's yarn_factor; --max_model_len at most 32,768 x factor")
    ap.add_argument('--out', default='data/runs')
    ap.add_argument('--max_active', type=int, default=0, help='0 = from KV capacity')
    a = ap.parse_args()

    cfg = load()
    assert cfg['taskset'] is not None, 'configs/taskset_v1.json missing: run abcdbench.taskset first'
    model = overrides(a, cfg)
    specs = run_specs(a.model, a.modes, a.cells, a.fmt, a.runs, model.get('revision'))

    assert a.fmt in model.get('formats', [a.fmt]), f'{a.model} cannot run the {a.fmt} format'
    backend = VllmBackend(model, cfg, yarn=a.fmt in model.get('yarn_formats', []))
    max_active = a.max_active
    if not max_active:
        per_run = max(projected_tokens(backend.template(s['mode']), s, cfg['protocol'],
                                       cfg['generation'], backend.thinks(s['mode'])) for s in specs)
        capacity = backend.kv_capacity_tokens()
        max_active = 4 if capacity is None else max(
            1, int(cfg['serving']['kv_fraction'] * capacity // per_run))
        print(f'KV capacity {capacity} tokens, projected {per_run} per run', flush=True)
    print(f'{len(specs)} runs, at most {max_active} at once', flush=True)
    try:
        asyncio.run(run_cell(specs, backend, cfg, a.out, max_active))
    finally:
        backend.shutdown()


if __name__ == '__main__':
    main()
