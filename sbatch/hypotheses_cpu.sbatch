#!/bin/bash
# CPU steps of the rule-report analysis (LOG 2026-12-03): collect every Stage 2 rule report once
# (judge --collect), or embed the collected reports with one embedder.
#   sbatch sbatch/hypotheses_cpu.sbatch collect
#   sbatch --dependency=afterok:<collect> sbatch/hypotheses_cpu.sbatch embed qwen3-embedding-4b
#SBATCH -J abcd_hyp_cpu
#SBATCH -p cpu_backfill
#SBATCH --requeue
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=1-00:00:00
#SBATCH --exclude=enc1-node3
#SBATCH --chdir=/ceph/behrens/adam_harris/Taskspace_abstraction_LLM/ABCDbench
#SBATCH -o sbatch/slurm_outputs/%x-%j.out
#SBATCH --open-mode=append
cd /ceph/behrens/adam_harris/Taskspace_abstraction_LLM/ABCDbench
source sbatch/env.sh
REPORTS=data/judge/reports_2026-12-03.json
if [ "$1" = collect ]; then
    [ -e $REPORTS ] || python -m abcdbench.judge --model llama3.3-70b \
        --runs data/stage2,data/stage2_cap16k,data/stage2_uncapped --collect $REPORTS
else
    python -m abcdbench.analysis.hypotheses embed $REPORTS "$2" --threads 16
fi
status=$?
echo EXIT=$status
exit $status
