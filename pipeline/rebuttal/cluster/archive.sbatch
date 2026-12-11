#!/bin/bash
# Archive everything the rebuttal generated on the cluster (not re-fetchable from the public mirror) to
# $ARCHIVE_ROOT as a few tarballs (the archive filesystem caps at 20k files), each with a file list and sha256.
# Idempotent: a tarball whose .sha256 exists and verifies is skipped. Preemptible: a preempted tarball has no .sha256 yet, so the requeued job redoes it.
#   sbatch rebuttal/cluster/archive.sbatch
##SBATCH --account=<SLURM_ACCOUNT>   # placeholder: pass --account=$SLURM_ACCOUNT to sbatch
#SBATCH --job-name=mr-archive
#SBATCH --nodes=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=08:00:00
#SBATCH --requeue
##SBATCH --comment=<PREEMPT_COMMENT>   # placeholder: site-specific, pass --comment=$PREEMPT_COMMENT
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
R=$RUN_ROOT
A=$ARCHIVE_ROOT/matilda-rebuttal
STAMP=20261205
mkdir -p "$A"
cd "$R"
M=code/data/movehead_cache

pack () {  # $1 = name, rest = paths relative to $R
  local name=$1; shift
  local tarf="$A/${name}_${STAMP}.tar"
  if [ -f "$tarf.sha256" ] && (cd "$A" && sha256sum -c --status "$(basename "$tarf").sha256"); then
    echo "skip $name (verified)"; return
  fi
  echo "pack $name: $*"
  tar -cf "$tarf" "$@"
  tar -tvf "$tarf" > "$tarf.list"
  (cd "$A" && sha256sum "$(basename "$tarf")" > "$(basename "$tarf").sha256")
  echo "done $name $(du -h "$tarf" | cut -f1) $(wc -l < "$tarf.list") entries"
}

# 1. results: every run (logs, checkpoints, per-row eval dumps), analysis, logs, task lists
pack results runs analysis logs diag sf_wave7.jsonl sf7_tasklist.txt sf7b_tasklist.txt \
     sf7c_tasklist.txt sf7d_tasklist.txt sf8_tasklist.txt m3fix_list.txt code/data/rebuttal

# 2. derived data: re-featurized splits (correct Maia-3), new engine sidecars, strict masks, checkpoints
pack derived_data $M/hi3k_support_m3fix $M/hi3k_query_m3fix $M/hi3k_heldout_m3fix \
     $M/lostyle_support_m3fix $M/lostyle_query_m3fix $M/lostyle_heldout_m3fix \
     $M/sf_sidecar_v7 $M/sf_sidecar_v8 $M/sf_sidecar_lc0_n100 $M/sf_sidecar_lc0_n800 \
     $M/sf_sidecar_lc0_n3200 $M/sf_sidecar_lc0_gpu800p $M/sf_sidecar_lc0_3k_n100 \
     $M/sf_sidecar_lc0_3k_n800 $M/sf_sidecar_lc0_3k_n3200 $M/sf_sidecar_lc0_3k_n12800 \
     $M/exclusion_masks_v2 $M/checkpoints

# 3. annotation intermediates + the gid/opponent positions (rebuildable but slow)
pack annotation code/data/sf_out code/data/sf_tasks code/data/positions

# 4. tools: Lc0 image/source/work, Maia-3 fine-tune cache, code snapshot (no data)
pack tools --exclude=code/data lc0 cache code
echo ALL-DONE
