#!/bin/bash
# Stage 1 pre-flight (gemma3-4b, then llama3.2-3b): their first GPU run. Both modes, numbered and grid,
# open/closed/told, 1 repeat, 2 told loops, with the heading-parse fix (LOG 2026-10-27, 13:16).
# Checks loading, the cued letter read and the CoT parse on two more tokenizers before Stage 1.
# gpu_lowp, 1 GPU.
#SBATCH -J abcd_spatial_gl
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
python -m abcdbench.spatial --model gemma3-4b --formats numbered,grid --forms open,closed,told \
    --repeats 1 --loops 2 --out data/spatial_smoke_gl && \
python -m abcdbench.spatial --model llama3.2-3b --formats numbered,grid --forms open,closed,told \
    --repeats 1 --loops 2 --out data/spatial_smoke_gl
status=$?
echo EXIT=$status
exit $status   # so SLURM records a failed run as FAILED
