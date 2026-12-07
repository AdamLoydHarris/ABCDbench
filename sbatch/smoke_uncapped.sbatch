#!/bin/bash
# Smoke of the uncapped configs before any uncapped Stage 2 run (plan 2026-11-09, Step 3): one
# session x 5 steps, H1 and H3, run 0, every probe. Checks: '-uncapped' (and '-yarn') in the
# config hash, window 131,072, no thought cut, the runner's own path end to end. gpt-oss high
# first (about 45 min at ~7 min a move), then Qwen3-8B thinking with YaRN x4 (minutes).
#SBATCH -J abcd_smoke_uncapped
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
python -m abcdbench.runner --model gpt-oss-120b --modes high --cells H1,H3 --fmt rowcol \
    --runs 0-0 --sessions 1 --steps 5 --uncapped --max_model_len 131072 --max_active 2 \
    --out data/smoke_uncapped \
&& python -m abcdbench.runner --model qwen3-8b --modes thinking --cells H1,H3 --fmt rowcol \
    --runs 0-0 --sessions 1 --steps 5 --uncapped --yarn --max_model_len 131072 --max_active 2 \
    --out data/smoke_uncapped
status=$?
echo EXIT=$status
exit $status   # so SLURM records a failed run as FAILED
