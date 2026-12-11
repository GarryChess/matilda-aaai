#!/bin/bash
# After the join array (item 3 of the camera-ready audit): verify every m79 sidecar exists and
# loads with the cache's row count; if any is missing, resubmit the join array and itself;
# else build the m79 run root and submit the parent run and, after it, the six chain runs.
# Idempotent: a marker file stops a requeued copy from submitting training twice.
#   sbatch --dependency=afterany:<join array> rebuttal/m79/finalize_m79.sbatch
#SBATCH --job-name=m79_final
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --output=logs/m79/%x-%j.out
set -uo pipefail
R=$RUN_ROOT; cd $R/code; PY=$R/env/venv/bin/python
SB="sbatch --parsable --account=${M79_ACCOUNT} -p ${M79_PARTITION} --requeue"
CM="--comment=${M79_COMMENT}"
[ -f ../m79_train.submitted ] && { echo "training already submitted: $(cat ../m79_train.submitted)"; exit 0; }
bad=$($PY - <<'PY'
import glob, numpy as np
from pathlib import Path
bad = []
for f in sorted(glob.glob("data/movehead_cache/*_m79/*.npz")):
    if "sf_sidecar" in f or "loelo_train" in f or ".p" in Path(f).name[:-4].split("__")[-1]:
        continue
    s = Path("data/movehead_cache/sf_sidecar_m79") / Path(f).name
    try:
        assert len(np.load(s)["sf_valid"]) == len(np.load(f)["target"])
    except Exception:
        bad.append(f)
print(len(bad))
PY
)
n=$(cat ../m79_finalize_tries 2>/dev/null || echo 0); echo $((n+1)) > ../m79_finalize_tries
if [ "$bad" != 0 ] && [ "$n" -ge 2 ]; then echo "$bad sidecars still missing after $n rejoins; giving up"; exit 1; fi
if [ "$bad" != 0 ]; then
  J=$($SB "$CM" --array=0-23 rebuttal/m79/join_m79.sbatch style_query,hi2800_query,hi3k_query,hi3k_support,hi2800_support,base_extra,style_support 24)
  $SB "$CM" --dependency=afterany:$J --export=ALL rebuttal/m79/finalize_m79.sbatch
  echo "$bad sidecars missing; rejoin $J"; exit 0
fi
bash rebuttal/m79/setup_root.sh
P=$($SB "$CM" --array=0 rebuttal/m79/train_m79.sbatch)
A=$($SB "$CM" --array=1-6 --dependency=afterok:$P rebuttal/m79/train_m79.sbatch)
echo "parent=$P arms=$A" | tee ../m79_train.submitted
$SB "$CM" --job-name=m79_pcheck --cpus-per-task=4 --mem=32G --time=03:00:00 \
  --output=$R/logs/m79/m79_pcheck-%j.out --wrap "cd $R/code && $PY rebuttal/m79/prior_check_m79.py > ../m79_prior_check.txt"
