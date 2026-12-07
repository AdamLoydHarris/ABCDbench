#!/bin/bash
# Stage 0 smoke v4b (qwen3-8b, thinking only): smoke v4's 8B thinking cells, rerun after the job was
# preempted and its resume refused (config hash; LOG 2026-10-27). The decisions of 2026-10-26 -- action-only reads the move after the
# "Answer:" cue, thinking capped at 8,192 (config). 2 sessions x 15 steps, so the hypothesis line
# reaches session 2. gpu_lowp, 1 GPU.
#SBATCH -J abcd_smoke4b_8b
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
python -m abcdbench.runner --model qwen3-8b --modes thinking --cells H1,H1+hyp \
    --fmt numbered --runs 0-0 --sessions 2 --steps 15 --out data/smoke_v4b
status=$?
echo EXIT=$status
exit $status   # so SLURM records a failed run as FAILED
