# -*- coding: utf-8 -*-
"""
@author: aharris

Courteous SLURM submission (configs/abcdbench.yaml, courtesy):
- every job on gpu_lowp, the low-priority GPU tier, with --requeue: higher tiers preempt ours, and
  the job resumes from its own logs (runner attempts / spatial trial keys). Not cpu_backfill:
  that partition is CPU-only by cluster policy.
- jobs go into `lanes`; each lane holds at most 2 GPUs and runs one job at a time
  (--dependency=singleton on the lane's job name); the worst case over all our lanes is held to
  courtesy.max_gpus_at_once (8 until 2026-12-23, then 12). Jobs not named abcd* (an interactive
  session) are not counted here, so leave room for them by hand
- the GPU type follows the model's memory needs; one type per job (SLURM gres)
- lanes are balanced biggest-first, but each lane submits its 1-GPU (L40S) jobs first: a lane
  is serial, and an H100/H200 job at its head would hold the lane while those cards are busy

    python -m abcdbench.launch spatial --models qwen3-4b,qwen3-8b --dry
"""
# %%
import argparse
import re
import subprocess

from abcdbench.config import load

# (gres type, count) by model: <= 2 GPUs per job so every job fits a lane
# gpu_lowp holds only L40S (48 GB), H100 and H200 cards
GPUS = {'qwen3-0.6b': ('l40s', 1), 'qwen3-1.7b': ('l40s', 1), 'gemma3-1b': ('l40s', 1),
        'qwen3-4b': ('l40s', 1), 'qwen3-8b': ('l40s', 1), 'qwen3-14b': ('l40s', 1),
        'qwen3-32b': ('h100', 2), 'gemma3-4b': ('l40s', 1), 'gemma3-12b': ('l40s', 1),
        'gemma3-27b': ('h100', 2), 'llama3.2-1b': ('l40s', 1), 'llama3.2-3b': ('l40s', 1),
        'llama3.1-8b': ('l40s', 1), 'llama3.3-70b': ('h200', 2), 'gpt-oss-120b': ('h100', 1),
        # new-model arm (2026-12-21): H200s for KV room at 150 steps with uncapped thinking
        'qwen3.6-35b-a3b': ('h200', 1), 'qwen3.6-27b': ('h200', 1), 'qwen3.6-27b-pp15': ('h200', 1),
        'gemma4-26b-a4b': ('h200', 1),
        'gemma4-31b': ('h200', 1), 'mistral-small-4': ('h200', 2), 'deepseek-v4-flash': ('h200', 2),
        # added 2026-12-22 (the 12-21 survey missed them)
        'qwen3.8-27b': ('h200', 1), 'qwen3.8-flash-next': ('h200', 2), 'qwen4-35b-a3b': ('h200', 1),
        'nemochonk-nano': ('h200', 1)}
LANE_GPUS = 2


def gpus_held(jobs):
    """The most GPUs our jobs can hold at once. A lane runs one job at a time, so it counts its
    largest job; a job outside the lanes (a smoke) counts in full. `jobs` = [(name, n_gpus)]."""
    lanes, other = {}, 0
    for name, n in jobs:
        if name.startswith('abcd_lane'):
            lanes[name] = max(lanes.get(name, 0), n)
        elif name.startswith('abcd'):
            other += n
    return sum(lanes.values()) + other


def queued_jobs():
    """(name, n_gpus) of our queued and running jobs."""
    out = subprocess.run(['squeue', '--me', '-h', '-o', '%j|%b'], capture_output=True, text=True,
                         check=True).stdout
    jobs = []
    for line in out.splitlines():
        name, tres = line.split('|', 1)
        m = re.search(r'gpu(?::\w+)?:(\d+)', tres)
        if m:
            jobs.append((name, int(m[1])))
    return jobs


def assign_lanes(models, n_lanes):
    """Greedy: the biggest jobs first, each to the lane with the least GPU-work so far."""
    load_ = [0] * n_lanes
    out = {}
    for m in sorted(models, key=lambda m: -GPUS[m][1]):
        lane = min(range(n_lanes), key=lambda i: load_[i])
        out[m] = lane
        load_[lane] += GPUS[m][1]
    return out


def command(stage, model, lane, cfg, args='', card=None, after=None):
    """`card` overrides the GPU type, never the count (= TP size): Stage 2 puts Qwen3-8B thinking
    on an H100 (3.3-3.7x an L40S's decode speed). `after`: job IDs ('1:2') this job also waits for
    (afterany), so it takes over their GPUs: the 8-GPU cap counts other projects too, which
    gpus_held does not see."""
    gres, n = GPUS[model]
    gres = card or gres
    assert n <= LANE_GPUS and gres in ('l40s', 'h100', 'h200')
    assert n == cfg['models'][model]['gpus'], f'{model}: models.yaml sets a different TP size'
    c = cfg['courtesy']
    module = {'spatial': 'abcdbench.spatial', 'runs': 'abcdbench.runner'}[stage]
    # --wrap runs under /bin/sh, which has no `source` builtin
    wrap = f'. sbatch/env.sh && python -m {module} --model {model} {args}'.strip()
    dependency = 'singleton' + (f',afterany:{after}' if after else '')
    return ['sbatch', '--parsable', '-J', f'abcd_lane{lane}', f'--dependency={dependency}',
            '--chdir=/ceph/behrens/adam_harris/Taskspace_abstraction_LLM/ABCDbench',
            '-p', c['sweep_partition'], '--requeue', f'--gres=gpu:{gres}:{n}',
            f'--cpus-per-task={4 * n}', f'--mem={64 * n}G', '--time=10-00:00:00',
            f"--exclude={c['exclude_nodes']}", '-o', 'sbatch/slurm_outputs/%x-%j.out',
            '--open-mode=append',                     # a requeue must not wipe the earlier log
            '--wrap', wrap]


def main():
    ap = argparse.ArgumentParser(description='Submit courteous ABCDbench jobs.')
    ap.add_argument('stage', choices=['spatial', 'runs'])
    ap.add_argument('--models', required=True)
    ap.add_argument('--lanes', type=int, default=4)
    ap.add_argument('--args', default='', help='extra arguments for the stage module')
    ap.add_argument('--card', default=None, choices=['l40s', 'h100', 'h200'],
                    help="GPU type for every job of this call; the count stays the model's TP size")
    ap.add_argument('--lane', type=int, default=None,
                    help='put every job of this call in this lane (several calls, e.g. Stage 2)')
    ap.add_argument('--after', default=None,
                    help="job IDs ('1:2') every job of this call also waits for (afterany)")
    ap.add_argument('--dry', action='store_true')
    a = ap.parse_args()

    cfg = load()
    models = a.models.split(',')
    lanes = {m: a.lane for m in models} if a.lane is not None else assign_lanes(models, a.lanes)
    held = gpus_held(queued_jobs() + [(f'abcd_lane{lanes[m]}', GPUS[m][1]) for m in models])
    assert held <= cfg['courtesy']['max_gpus_at_once'], f'up to {held} GPUs could run at once'
    for model in sorted(lanes, key=lambda m: ((a.card or GPUS[m][0]) != 'l40s', GPUS[m][1])):
        lane = lanes[model]
        cmd = command(a.stage, model, lane, cfg, a.args, a.card, a.after)
        if a.dry:
            print(' '.join(cmd))
        else:
            job = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()
            print(f'{model}: job {job}, lane {lane}')


if __name__ == '__main__':
    main()
