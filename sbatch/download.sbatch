#!/bin/bash
# Stage 1 weights, ~360 GB, CPU only. Needs internet, so HF_HUB_OFFLINE is switched off here.
#SBATCH -J abcd_download
#SBATCH -p cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=10-00:00:00
#SBATCH -o sbatch/slurm_outputs/%x-%j.out
#SBATCH --open-mode=append
cd /ceph/behrens/adam_harris/Taskspace_abstraction_LLM/ABCDbench
source sbatch/env.sh
export HF_HUB_OFFLINE=0
python sbatch/download.py qwen3-0.6b qwen3-1.7b llama3.2-1b llama3.2-3b gemma3-1b gemma3-4b \
    llama3.1-8b gemma3-12b qwen3-14b gemma3-27b qwen3-32b llama3.3-70b
status=$?
echo EXIT=$status
exit $status   # so SLURM records a failed run as FAILED
