#!/bin/bash
# Stage 0 spatial smoke (qwen3-8b): the spatial test's first real-model run. All 3 modes, numbered
# and grid, open/closed/told, 1 repeat, 4 told loops. Measures thinking length on navigation
# prompts for the Stage 1 cost projection. gpu_lowp, 1 GPU.
#SBATCH -J abcd_spatial_smoke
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
python -m abcdbench.spatial --model qwen3-8b --formats numbered,grid --forms open,closed,told \
    --repeats 1 --loops 4 --out data/spatial_smoke
status=$?
echo EXIT=$status
exit $status   # so SLURM records a failed run as FAILED
