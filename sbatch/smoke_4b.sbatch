#!/bin/bash
# Stage 0 plumbing smoke run: Qwen3-4B, 3 modes on one engine, H1 and H1+hyp, 1 session x 75 steps,
# every probe. gpu_lowp (low-priority GPU tier, preemptible; runs resume from their logs), 1 GPU.
#SBATCH -J abcd_smoke4b
#SBATCH -p gpu_lowp
#SBATCH --requeue
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=10-00:00:00
#SBATCH --exclude=enc1-node3
#SBATCH -o sbatch/slurm_outputs/%x-%j.out
#SBATCH --open-mode=append
cd /ceph/behrens/adam_harris/Taskspace_abstraction_LLM/ABCDbench
source sbatch/env.sh
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python -m abcdbench.runner --model qwen3-4b --max_model_len 32768 --modes action,cot,thinking --cells H1,H1+hyp \
    --fmt numbered --runs 0-0 --sessions 1 --out data/smoke
status=$?
echo EXIT=$status
exit $status   # so SLURM records a failed run as FAILED
