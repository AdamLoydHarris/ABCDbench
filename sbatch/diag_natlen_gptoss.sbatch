#!/bin/bash
# Diagnostic: gpt-oss-120b high's natural thinking length, uncapped, on rebuilt Stage 2 requests
# (LOG 2026-11-09; Adam: measure first, then runs per cell from a cost table). One H100; the
# script stops when Adam's other jobs hold 8 GPUs.
#SBATCH -J abcd_natlen_gptoss
#SBATCH -p gpu_lowp
#SBATCH --requeue
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=10-00:00:00
#SBATCH --exclude=enc1-node3
#SBATCH --chdir=/ceph/behrens/adam_harris/Taskspace_abstraction_LLM/ABCDbench
#SBATCH -o sbatch/slurm_outputs/%x-%j.out
#SBATCH --open-mode=append
cd /ceph/behrens/adam_harris/Taskspace_abstraction_LLM/ABCDbench
source sbatch/env.sh
python sbatch/diag_natural_length.py gpt-oss-120b data/stage2 'gpt-oss-120b__high__*' \
    --runs 0-4 --moves 12 --rules 3 --active 4
status=$?
echo EXIT=$status
exit $status   # so SLURM records a failed run as FAILED
