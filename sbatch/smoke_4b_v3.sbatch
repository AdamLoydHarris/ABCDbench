#!/bin/bash
# Stage 0 smoke v3 (qwen3-4b): move read at the letter's own position + CoT force-close; 1 session x 10 steps;
# thinking cap 4,096; step timestamps for the cost projection. gpu_lowp, 1 GPU.
#SBATCH -J abcd_smoke34b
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
    --fmt numbered --runs 0-0 --sessions 1 --steps 10 --out data/smoke_v3
status=$?
echo EXIT=$status
exit $status   # so SLURM records a failed run as FAILED
