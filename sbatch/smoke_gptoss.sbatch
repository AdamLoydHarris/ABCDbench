#!/bin/bash
# Stage 0 smoke, gpt-oss-120b on one H100: harmony template, low vs high effort, 1 session x 10 steps,
# every probe. Thinking cap 16,384 so the natural reasoning length per step is measured, not cut.
#SBATCH -J abcd_smoke_oss
#SBATCH -p gpu_lowp
#SBATCH --requeue
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=10-00:00:00
#SBATCH --exclude=enc1-node3
#SBATCH -o sbatch/slurm_outputs/%x-%j.out
#SBATCH --open-mode=append
cd /ceph/behrens/adam_harris/Taskspace_abstraction_LLM/ABCDbench
source sbatch/env.sh
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python -m abcdbench.runner --model gpt-oss-120b --modes low,high --cells H1,H1+hyp \
    --fmt numbered --runs 0-0 --sessions 1 --steps 10 --thinking_cap 16384 --max_model_len 32768 \
    --out data/smoke_gptoss
status=$?
echo EXIT=$status
exit $status   # so SLURM records a failed run as FAILED
