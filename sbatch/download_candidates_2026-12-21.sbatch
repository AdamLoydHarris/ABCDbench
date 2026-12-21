#!/bin/bash
# New-model ceiling arm weights (LOG 2026-12-21), ~650 GB, CPU only. Needs internet, so HF_HUB_OFFLINE
# is switched off here.
#SBATCH -J abcd_download_new
#SBATCH -p cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=10-00:00:00
#SBATCH -o sbatch/slurm_outputs/%x-%j.out
#SBATCH --open-mode=append
cd /ceph/behrens/adam_harris/Taskspace_abstraction_LLM/ABCDbench
source sbatch/env.sh
export HF_HUB_OFFLINE=0
python sbatch/download_candidates_2026-12-21.py "$@"
status=$?
echo EXIT=$status
exit $status   # so SLURM records a failed run as FAILED
