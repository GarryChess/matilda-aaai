#!/bin/bash
# Search grid, whole chain: select -> search array -> score array -> analyze (Slurm dependencies).
# Site-specific flags come from the environment: SLURM_ACCOUNT, PARTITION, PREEMPT_COMMENT.
#   cd $RUN_ROOT/code && bash rebuttal/searchgrid/sg_chain.sh
set -euo pipefail
RUN_ROOT=${RUN_ROOT:-$RUN_ROOT}
F=(--account=$SLURM_ACCOUNT -p $PARTITION --requeue)
[ -n "${PREEMPT_COMMENT:-}" ] && F+=(--comment="$PREEMPT_COMMENT")
mkdir -p $RUN_ROOT/logs/sg
cd $RUN_ROOT/code
if [ ! -f data/sg/select.json ]; then
  srun "${F[@]}" -c 4 --mem=24G -t 01:00:00 -J sg_select $RUN_ROOT/env/venv/bin/python rebuttal/searchgrid/sg_select.py
fi
N=$(python3 -c "import json;print(json.load(open('data/sg/select.json'))['chunks'])")
S=$(sbatch --parsable "${F[@]}" --array=0-$((N-1)) rebuttal/searchgrid/sg_search.sbatch)
C=$(sbatch --parsable "${F[@]}" --dependency=afterok:$S --array=0-5 rebuttal/searchgrid/sg_score.sbatch)
A=$(sbatch --parsable "${F[@]}" --dependency=afterany:$C -c 4 --mem=32G -t 02:00:00 -J sg_analyze \
     -o $RUN_ROOT/logs/sg/sg_analyze-%j.out --wrap "cd $RUN_ROOT/code && $RUN_ROOT/env/venv/bin/python rebuttal/searchgrid/sg_analyze.py")
echo "search=$S score=$C analyze=$A"
