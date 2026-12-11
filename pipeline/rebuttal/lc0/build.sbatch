#!/bin/bash
# Build lc0.sif on a compute node (login-node /dev/shm + NFS tmp both fail/stall on extraction).
##SBATCH --account=<SLURM_ACCOUNT>   # placeholder: pass --account=$SLURM_ACCOUNT to sbatch
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
L=$RUN_ROOT/lc0
for d in "${SLURM_TMPDIR:-}" /state/partition1 /tmp; do [ -n "$d" ] && [ -w "$d" ] && break; done
df -h "$d"
unset APPTAINER_BIND SINGULARITY_BIND APPTAINER_BINDPATH SINGULARITY_BINDPATH
export APPTAINER_TMPDIR=$d/lc0b_$SLURM_JOB_ID; mkdir -p $APPTAINER_TMPDIR
apptainer build --fakeroot $APPTAINER_TMPDIR/lc0.sif $L/../code/rebuttal/lc0/lc0.def
cp $APPTAINER_TMPDIR/lc0.sif $L/lc0.sif.tmp && mv $L/lc0.sif.tmp $L/lc0.sif
apptainer exec $L/lc0.sif lc0 --help | head -5
rm -rf $APPTAINER_TMPDIR
echo BUILD OK
