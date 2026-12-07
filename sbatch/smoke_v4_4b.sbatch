#!/bin/bash
# Stage 0 smoke v4 (qwen3-4b): the decisions of 2026-10-26 -- action-only reads the move after the
# "Answer:" cue, thinking capped at 8,192 (config). 2 sessions x 15 steps, so the hypothesis line
# reaches session 2. gpu_lowp, 1 GPU.
#SBATCH -J abcd_smoke4_4b
#SBATCH -p gpu_lowp
#SBATCH --requeue
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=10-00:00:00
#SBATCH --exclude=enc1-node3
#SBATCH -o sbatch/slurm_outputs/%x-%j.out
#SBATCH --open-mode=append
cd /ceph/behrens/adam_harris/Taskspace_abstraction_LLM/ABCDbench
source sbatch/env.sh
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python -m abcdbench.runner --model qwen3-4b --modes action,cot,thinking --cells H1,H1+hyp \
    --fmt numbered --runs 0-0 --sessions 2 --steps 15 --out data/smoke_v4
status=$?
echo EXIT=$status
exit $status   # so SLURM records a failed run as FAILED
