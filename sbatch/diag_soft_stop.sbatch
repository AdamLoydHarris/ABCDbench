#!/bin/bash
# Diagnostic: Qwen's soft stop on Stage 2 steps cut at the thinking cap (LOG 2026-10-30).
# One H100 (gpt-oss-120b needs it); the script stops when Adam's other jobs hold 8 GPUs.
#SBATCH -J abcd_softstop
#SBATCH -p gpu_lowp
#SBATCH --requeue
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=10-00:00:00
#SBATCH --exclude=enc1-node3
#SBATCH -o sbatch/slurm_outputs/%x-%j.out
#SBATCH --open-mode=append
cd /ceph/behrens/adam_harris/Taskspace_abstraction_LLM/ABCDbench
source sbatch/env.sh
python sbatch/diag_soft_stop.py qwen3-8b 'qwen3-8b__thinking__*' 300 99 && \
python sbatch/diag_soft_stop.py gpt-oss-120b 'gpt-oss-120b__high__*' 300 100
status=$?
echo EXIT=$status
exit $status   # so SLURM records a failed run as FAILED
