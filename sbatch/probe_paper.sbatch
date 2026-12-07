#!/bin/bash
# Paper/task knowledge probe (LOG 2026-12-03; Adam: is the mouse paper in the training data?).
# Every model in turn, one process each (GPU memory freed between models); a rerun skips what is
# done. Short limit so backfill can place it.
#   sbatch --gres=gpu:h200:1 sbatch/probe_paper.sbatch 1 <models...>
#   sbatch --gres=gpu:h200:2 --mem=128G --cpus-per-task=8 sbatch/probe_paper.sbatch 2 llama3.3-70b
#SBATCH -J abcd_probe
#SBATCH -p gpu_lowp
#SBATCH --requeue
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=0-08:00:00
#SBATCH --exclude=enc1-node3
#SBATCH --chdir=/ceph/behrens/adam_harris/Taskspace_abstraction_LLM/ABCDbench
#SBATCH -o sbatch/slurm_outputs/%x-%j.out
#SBATCH --open-mode=append
cd /ceph/behrens/adam_harris/Taskspace_abstraction_LLM/ABCDbench
source sbatch/env.sh
tp=$1; shift
status=0
for m in "$@"; do
    python sbatch/probe_paper.py "$m" --tp "$tp" || status=1
done
echo EXIT=$status
exit $status
