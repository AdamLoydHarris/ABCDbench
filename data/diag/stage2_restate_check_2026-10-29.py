"""Stage 2 (LOG 2026-10-29): did the real requests carry the restated cell? The runner logs each
request's length (`prompt_len`), not its ids. This rebuilds every move and probe request of a
run's logged steps with the runner's own Run methods and the backend's own template code (real
tokenizer, no engine), with and without the restated line, and counts which length vLLM saw.
Read-only: the rebuilt Run writes nothing (its folder is a scratch directory).

    . sbatch/env.sh; python data/diag/stage2_restate_check_2026-10-29.py data/stage2/<cell>/run<i>
"""
import sys
import tempfile
from pathlib import Path

from transformers import AutoTokenizer

from abcdbench import prompts
from abcdbench.backend import VllmBackend
from abcdbench.config import load
from abcdbench.runner import Run, read_attempts


def stub(model, cfg):
    """VllmBackend's template code without an engine."""
    b = object.__new__(VllmBackend)
    b.model, b.gen, b.name, b._templates = model, cfg['generation'], model['key'], {}
    b.tokenizer = AutoTokenizer.from_pretrained(model['hf'], revision=model.get('revision'))
    b.encode = lambda text: b.tokenizer.encode(text, add_special_tokens=False)   # noqa: E731
    return b


def check(run_dir):
    records = read_attempts(Path(run_dir))
    head = records[0]
    cfg = load()
    spec = head['spec']
    run = Run(spec, stub(cfg['models'][spec['model']], cfg), cfg, tempfile.mkdtemp())
    p, mode, fmt = run.p, spec['mode'], spec['fmt']
    run.context = list(run.template.prefix) + run.template.encode(
        prompts.intro(spec['hint'], fmt, p['n_steps'], p['n_sessions']) + '\n\n')
    probes = {(r['session'], r['step'], r['kind']): r for r in records if r['type'] == 'probe'}
    steps = sorted((r for r in records if r['type'] == 'step'),
                   key=lambda r: (r['session'], r['step']))
    counts = {'restated': 0, 'plain': 0, 'neither': 0}

    def tally(logged, question):
        n = {'restated': len(run.template.ids(run.context, question(run.here()))),
             'plain': len(run.template.ids(run.context, question(None)))}
        key = next((k for k, v in n.items() if v == logged), 'neither')
        counts[key] += 1
        return n

    assert run.restate, 'config v3 sets protocol.restate'
    env, k = None, 0
    for r in steps:
        if r['session'] != k:
            if k:                                       # the finished session's end probes
                for kind in ('rule', 'recall'):
                    if (k, p['n_steps'], kind) in probes:
                        tally(probes[k, p['n_steps'], kind]['prompt_len'],
                              lambda w, kind=kind: prompts.probe(kind, mode, w))
                if spec['arm'] == 'hypothesis':
                    run.hypothesis = probes[k, p['n_steps'], 'rule']['report']
            k = r['session']
            env = run.begin_session(k)
        tally(r['prompt_len'], lambda w: prompts.instruction(mode, w))
        node, reward = run.move(env, r['action'])
        assert (node, reward) == (r['node'], r['reward'])
        run.node = node
        run.add(prompts.step_line(r['step'], r['action'], reward, node, fmt))
        if (k, r['step'], 'predict') in probes:
            tally(probes[k, r['step'], 'predict']['prompt_len'],
                  lambda w: prompts.probe('predict', mode, w))
    print(f"{run_dir}: header prompt_hash {head['prompt_hash']} "
          f"(RESTATE_HASH {prompts.RESTATE_HASH}), config_hash {head['config_hash']}; "
          f"{len(steps)} steps; requests matching the restated length {counts['restated']}, "
          f"the plain length {counts['plain']}, neither {counts['neither']}")


if __name__ == '__main__':
    for d in sys.argv[1:]:
        check(d)
