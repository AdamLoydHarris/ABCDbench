#!/bin/bash
# Diagnostic: first-option bias and cued answers in action-only mode (Qwen3-8B, Qwen3-4B).
#SBATCH -J abcd_diag
#SBATCH -p gpu_lowp
#SBATCH --requeue
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=10-00:00:00
#SBATCH --exclude=enc1-node3
#SBATCH -o sbatch/slurm_outputs/%x-%j.out
#SBATCH --open-mode=append
cd /ceph/behrens/adam_harris/Taskspace_abstraction_LLM/ABCDbench
source sbatch/env.sh
python sbatch/diag_first_option.py qwen3-8b && python sbatch/diag_first_option.py qwen3-4b
status=$?
echo EXIT=$status
exit $status   # so SLURM records a failed run as FAILED
