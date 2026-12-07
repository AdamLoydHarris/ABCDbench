#!/bin/bash
# Smoke of the Stage 1 v2 rerun (parser v2, CoT cap 2,048, cued action-only routes, answer_cut;
# decisions 2026-10-27, LOG 2026-10-28): qwen3-0.6b, then llama3.1-8b, with the rerun plan
# (CoT all forms, action-only routes), numbered and grid, 1 repeat, 2 told loops.
# gpu_lowp, 1 GPU.
#SBATCH -J abcd_spatial_v3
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
for m in qwen3-0.6b llama3.1-8b; do
  python -m abcdbench.spatial --model $m --formats numbered,grid --plan cot=open,closed,told/action=open \
      --repeats 1 --loops 2 --out data/spatial_smoke_v3 || exit 1
done
echo EXIT=0
