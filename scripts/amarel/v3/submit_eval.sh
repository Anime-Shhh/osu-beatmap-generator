#!/bin/bash
# Phase-4 evaluation once training finishes: v3 on oracle grids (scores R+G) and the full cascade
# (T grids), scored with the human ceiling into one table.
# Usage: submit_eval.sh [AFTER_JOBIDS]   (colon-separated, e.g. the T:R:G training job ids)
#   V3_EVAL_SUFFIX=-fix   name the systems v3-oracle-fix, ... (a new name for new inference code)
#   V3_EVAL_HUMANG=0      skip the human-only-placement (G0) oracle system
#   V3_EVAL_RESCORE="sys ..."  also rescore existing systems (after a metrics change)
set -euo pipefail
after="${1:-}"
repo="$(cd "$(dirname "$0")/../../.." && pwd)"
snap="$("$repo/scripts/amarel/v3/snapshot.sh" eval)"
cd "$snap"
RUNS=/scratch/$USER/osu_project/runs
T=$RUNS/v3-timing-base R=$RUNS/v3-rhythm-base G=$RUNS/v3-placement-base G0=$RUNS/v3-placement-base-human
dep=(); [[ -n "$after" ]] && dep=(--dependency="afterok:$after")
x="${V3_EVAL_SUFFIX:-}"
o=$(sbatch --parsable "${dep[@]}" scripts/amarel/v3/eval_generate.sbatch "v3-oracle$x" "$R" "$G")
f=$(sbatch --parsable "${dep[@]}" scripts/amarel/v3/eval_generate.sbatch "v3-full$x" "$R" "$G" "$T")
jobs="$o:$f"; systems=("v3-oracle$x" "v3-oracle$x-raw" "v3-full$x" "v3-full$x-raw"); h=skipped
if [[ "${V3_EVAL_HUMANG:-1}" != 0 ]]; then
  h=$(sbatch --parsable "${dep[@]}" scripts/amarel/v3/eval_generate.sbatch "v3-oracle-humanG$x" "$R" "$G0")
  jobs="$jobs:$h"; systems+=("v3-oracle-humanG$x" "v3-oracle-humanG$x-raw")
fi
read -r -a extra <<< "${V3_EVAL_RESCORE:-}"
s=$(sbatch --parsable --dependency="afterok:$jobs" scripts/amarel/v3/eval_score.sbatch "${systems[@]}" ${extra[@]+"${extra[@]}"})
echo "snapshot=$snap oracle=$o oracle_humanG=$h full=$f score=$s"
