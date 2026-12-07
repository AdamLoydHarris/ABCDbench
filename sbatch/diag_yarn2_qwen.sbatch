#!/bin/bash
# Qwen3-8B thinking with YaRN x2 (LOG 2026-11-09: x4 passed navigation but thinks 1.8-4.3x longer;
# Adam chose to check x2 first). Same trials, plan and seeds as the x4 job, at a 65,536 window.
# 1) Navigation in row/column with the restated cell, served with YaRN: short closed loop, deep
#    check, told loop, against Stage 1's 1.000 / 0.986 / 0.897 without YaRN. Pass: closed and
#    deep >= 0.9.
# 2) Natural thinking length, uncapped, on 60 late moves (sessions 16-20) of the 16k H1/H3 runs,
#    the moves the window clipped; at x2 a thought has ~32k before the 65,536 window.
# One H100; step 2 stops when Adam's other jobs hold 8 GPUs.
#SBATCH -J abcd_yarn2_qwen
#SBATCH -p gpu_lowp
#SBATCH --requeue
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=10-00:00:00
#SBATCH --exclude=enc1-node3
#SBATCH --chdir=/ceph/behrens/adam_harris/Taskspace_abstraction_LLM/ABCDbench
#SBATCH -o sbatch/slurm_outputs/%x-%j.out
#SBATCH --open-mode=append
cd /ceph/behrens/adam_harris/Taskspace_abstraction_LLM/ABCDbench
source sbatch/env.sh
python -m abcdbench.spatial --model qwen3-8b --modes thinking --formats rowcol --restate --yarn \
    --yarn_factor 2 --forms closed,deep,told --out data/spatial_yarn2_2026-11-09 && \
python sbatch/diag_natural_length.py qwen3-8b data/stage2_cap16k \
    'qwen3-8b__thinking__H1__*,qwen3-8b__thinking__H3__*' --sessions 16-20 --moves 30 --rules 0 \
    --yarn --yarn_factor 2 --active 6
status=$?
echo EXIT=$status
exit $status   # so SLURM records a failed run as FAILED
