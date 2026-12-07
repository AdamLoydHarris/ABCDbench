# -*- coding: utf-8 -*-
"""
Created on Tue Oct 27 2026

@author: aharris

The launcher's GPU requests match each model's tensor-parallel size, and stay within a lane.
"""
from abcdbench.config import load
from abcdbench.launch import GPUS, LANE_GPUS, command


def test_gpu_requests_match_tensor_parallel_size():
    cfg = load()
    assert set(GPUS) == set(cfg['models'])
    for model, (gres, n) in GPUS.items():
        assert n == cfg['models'][model]['gpus'], model
        assert n <= LANE_GPUS and gres in ('l40s', 'h100', 'h200'), model
        cmd = command('spatial', model, 0, cfg)
        assert f'--gres=gpu:{gres}:{n}' in cmd and '--time=10-00:00:00' in cmd
        assert '--open-mode=append' in cmd and '--requeue' in cmd


def test_the_wrapped_command_runs_under_sh():
    """sbatch --wrap uses /bin/sh: `source` killed all 11 first Stage 1 jobs (2026-10-27)."""
    import subprocess
    wrap = command('spatial', 'qwen3-0.6b', 0, load())[-1]
    assert not wrap.startswith('source')
    probe = wrap.split('&&')[0] + '&& echo ok'
    assert subprocess.run(['/bin/sh', '-c', probe], capture_output=True, text=True).stdout == 'ok\n'


def test_lanes_count_their_largest_job_and_smokes_count_in_full():
    from abcdbench.launch import gpus_held
    jobs = [('abcd_lane0', 1), ('abcd_lane0', 2), ('abcd_lane1', 1), ('abcd_smoke4b', 1),
            ('bash', 4)]
    assert gpus_held(jobs) == 2 + 1 + 1


def test_a_card_override_keeps_the_count():
    cfg = load()
    assert '--gres=gpu:h100:1' in command('runs', 'qwen3-8b', 0, cfg, card='h100')
    assert '--gres=gpu:h100:2' in command('runs', 'qwen3-32b', 0, cfg, card='h100')
