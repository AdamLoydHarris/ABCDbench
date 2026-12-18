#!/bin/bash
# The rule-report judge: run one judge model over every Stage 2 rule report, read from the JSON
# that `judge --collect` wrote on CPU. The first 50 reports of each root (spread over cells) are
# a gate: over 5% unparsed or cut stops the job.
#   sbatch --gres=gpu:h200:2 --mem=128G --cpus-per-task=8 sbatch/judge.sbatch llama3.3-70b
#   sbatch --gres=gpu:h200:1 sbatch/judge.sbatch gpt-oss-120b [reports JSON]
# Uses H200s rather than H100s to avoid competing with H100-bound Stage 2 runs.
#SBATCH -J abcd_judge
#SBATCH -p gpu_lowp
#SBATCH --requeue
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=10-00:00:00
#SBATCH --exclude=enc1-node3
#SBATCH --chdir=/ceph/behrens/adam_harris/Taskspace_abstraction_LLM/ABCDbench
#SBATCH -o sbatch/slurm_outputs/%x-%j.out
#SBATCH --open-mode=append
cd /ceph/behrens/adam_harris/Taskspace_abstraction_LLM/ABCDbench
source sbatch/env.sh
ITEMS=${2:-data/judge/reports_2026-12-03.json}   # optional 2nd arg: a later collect (12-08 adds run 4)
python -m abcdbench.judge --model "$1" --runs data/stage2,data/stage2_cap16k,data/stage2_uncapped \
    --items "$ITEMS" --out data/judge --gate 50
status=$?
echo EXIT=$status
exit $status   # so SLURM records a failed run as FAILED
