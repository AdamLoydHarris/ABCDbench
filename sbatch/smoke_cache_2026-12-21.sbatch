#!/bin/bash
# New-model arm, step 3, the prefix-cache smoke alone (LOG 2026-12-21): the same runner call as step 4
# of new_models_checks_2026-12-21.sbatch, for a model whose check job ran it with '--runs 0' before the
# runner accepted one run number (qwen3.6-35b-a3b, job 4538014). Args: MODEL MODE.
#   sbatch -J abcd_lane1 --dependency=singleton --gres=gpu:h200:1 [the check jobs' other flags] \
#       sbatch/smoke_cache_2026-12-21.sbatch qwen3.6-35b-a3b thinking
set -u
cd /ceph/behrens/adam_harris/Taskspace_abstraction_LLM/ABCDbench
source sbatch/env.sh
M=$1; MODE=$2
echo "== smoke $M ($MODE) on $(hostname), $(date -u +%FT%H:%M)"
python -m abcdbench.runner --model "$M" --modes "$MODE" --cells H1 --fmt rowcol --runs 0 \
    --sessions 1 --steps 12 --uncapped --max_active 1 --out data/smoke_new_2026-12-21
status=$?
echo "== $M done $(date -u +%FT%H:%M)"
echo EXIT=$status
exit $status
