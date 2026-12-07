#!/bin/bash
# Stage 0 spatial smoke v2 (qwen3-8b, CoT only): rerun after the code-fence parse fix (LOG 2026-10-27);
# numbered and grid, open/closed/told, 1 repeat, 4 told loops. Checks the fix on real replies.
# gpu_lowp, 1 GPU.
#SBATCH -J abcd_spatial_smoke2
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
python -m abcdbench.spatial --model qwen3-8b --modes cot --formats numbered,grid --forms open,closed,told \
    --repeats 1 --loops 4 --out data/spatial_smoke_v2
status=$?
echo EXIT=$status
exit $status   # so SLURM records a failed run as FAILED
