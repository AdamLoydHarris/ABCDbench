#!/bin/bash
# New-model arm, step 3 (Adam, 2026-12-21; LOG 2026-12-21): the checks for one model, in order. Each
# step resumes from its own output after a requeue. v2 of new_models_checks_2026-12-21.sbatch: an
# optional 4th arg TAG suffixes every output folder (navigation, paper probe, smoke) and the
# natural-length files, so a rerun at new settings writes beside the first run instead of resuming
# into it. First use: qwen3.6-35b-a3b at its card's presence_penalty 1.5 (TAG _pp15); its first
# run (job 4538014) used 0.0.
#   1 navigation: closed, deep (scripted 20 x 75 history, ~33k) and deep150 (20 x 150, ~66k), row/
#     column, RESTATE, uncapped thinking -> data/spatial_new_2026-12-21$TAG
#   2 gate: closed and deep >= 0.9 for a mode (Stage 1's rule); modes that fail stop here
#   3 paper-knowledge probe, as on 2026-12-03 (window 16,384, the config's thinking cap)
#     -> data/diag/paper_probe_2026-12-03 (no TAG) or data/diag/paper_probe_2026-12-21$TAG
#   4 prefix-cache smoke, first passing mode: runner, H1, run 0, 1 session x 12 steps, uncapped
#     -> data/smoke_new_2026-12-21$TAG
#   5 natural thinking length, every passing mode: gpt-oss high uncapped H1 and H3, runs 0-4,
#     replayed through this model (6 moves + 2 rule reports per cell x 5-session block)
#     -> data/diag/natural_length_<model>-<mode>_2026-12-21$TAG.jsonl (same seed, same sample)
#   sbatch -J abcd_lane1 --dependency=singleton --gres=gpu:h200:1 --cpus-per-task=4 --mem=64G \
#       [launch.py's other flags] sbatch/new_models_checks_2026-12-21_v2.sbatch qwen3.6-35b-a3b thinking 16 _pp15
set -u
cd /ceph/behrens/adam_harris/Taskspace_abstraction_LLM/ABCDbench
source sbatch/env.sh
M=$1; MODES=$2; ACTIVE=${3:-16}; TAG=${4:-}
NAV=data/spatial_new_2026-12-21$TAG
PROBE=data/diag/paper_probe_2026-12-03
[ -n "$TAG" ] && PROBE=data/diag/paper_probe_2026-12-21$TAG
status=0
echo "== $M ($MODES) TAG '$TAG' on $(hostname), $(date -u +%FT%H:%M)"
python -m abcdbench.spatial --model "$M" --modes "$MODES" --formats rowcol --forms closed,deep,deep150 \
    --restate --uncapped --max_active "$ACTIVE" --out "$NAV" || status=1
PASS=$(python - "$M" "$MODES" "$NAV" <<'EOF'
import sys
from abcdbench.analysis.stage1 import table
model, modes, root = sys.argv[1], sys.argv[2].split(','), sys.argv[3]
t = table(root)
t = t[t.model == model]
print(t.to_string(index=False), file=sys.stderr)
cell = lambda mode, form: t[(t['mode'] == mode) & (t.form == form)]     # noqa: E731
print(','.join(m for m in modes
               if all(len(cell(m, f)) and cell(m, f).rate.min() >= 0.9 for f in ('closed', 'deep'))))
EOF
)
echo "== gate (closed and deep >= 0.9): passing modes '$PASS'"
python sbatch/probe_paper.py "$M" --out "$PROBE" || status=1
if [ -n "$PASS" ]; then
    python -m abcdbench.runner --model "$M" --modes "${PASS%%,*}" --cells H1 --fmt rowcol --runs 0 \
        --sessions 1 --steps 12 --uncapped --max_active 1 --out "data/smoke_new_2026-12-21$TAG" || status=1
    for mode in ${PASS//,/ }; do
        python sbatch/diag_natural_length.py "$M" data/stage2_uncapped \
            'gpt-oss-120b__high__H1__rowcol,gpt-oss-120b__high__H3__rowcol' --runs 0-4 --moves 6 \
            --rules 2 --active 8 --as_mode "$mode" --window 262144 --date "2026-12-21$TAG" || status=1
    done
fi
echo "== $M done $(date -u +%FT%H:%M)"
echo EXIT=$status
exit $status
