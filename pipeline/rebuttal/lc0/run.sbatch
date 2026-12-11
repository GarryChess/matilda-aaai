#!/bin/bash
# Lc0 frontier annotation in the lc0.sif container (resumable; requeued on preemption).
#   GPU: sbatch --job-name=lc0-f --gres=gpu:a100:1 --cpus-per-task=32 rebuttal/lc0/run.sbatch 800,100,3200 cuda 32 [IN] [OUT_PREFIX] [MAX_ROWS]
#   (budgets run in sequence; OUT dir = <OUT_PREFIX>_n<budget>, default work/out_n<budget>)
#   CPU: sbatch --job-name=lc0-chk --cpus-per-task=4 rebuttal/lc0/run.sbatch 800 blas 4 work/check_in work/check_blas 40
#   CPU frontier (July backend; OPENBLAS_CORETYPE=SkylakeX reproduced July bit-for-bit on 159/160 check rows,
#   Haswell/Zen 155/160): sbatch --export=ALL,OPENBLAS_CORETYPE=SkylakeX -x <GPU nodes> --cpus-per-task=14 \
#        rebuttal/lc0/run.sbatch 800,100,3200 blas 14 work/in_strict50 work/cpu
##SBATCH --account=<SLURM_ACCOUNT>   # placeholder: pass --account=$SLURM_ACCOUNT to sbatch
#SBATCH --nodes=1
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --requeue
##SBATCH --comment=<PREEMPT_COMMENT>   # placeholder: site-specific, pass --comment=$PREEMPT_COMMENT
#SBATCH --output=logs/%x-%j.out
set -uo pipefail
BUDGETS=$1 BACKEND=$2 NPROC=$3
L=$RUN_ROOT/lc0
IN=$L/${4:-work/in} PRE=$L/${5:-work/out}
OPTS="--weights=/nets/net.pb.gz --backend=$BACKEND"
# blas is the July backend (its defaults: minibatch 7, no task workers); pin them on cuda
[ "$BACKEND" = blas ] || OPTS="$OPTS --minibatch-size=7 --task-workers=0"
# the preemptible partition also lands on GPU hosts without AVX-512: fall back to the AVX2 kernel (155/160 bit-identical
# check rows vs 159/160); the kernel is recorded per row (`kern`)
if [ "${OPENBLAS_CORETYPE:-}" = SkylakeX ] && ! grep -q avx512f /proc/cpuinfo; then export OPENBLAS_CORETYPE=Haswell; fi
[ "$BACKEND" = blas ] && export KERN=${OPENBLAS_CORETYPE:-auto} || export KERN=$BACKEND
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
echo "$(hostname) restart=${SLURM_RESTART_COUNT:-0} $(date) budgets=$BUDGETS $OPTS"
NV=""; [ "$BACKEND" = blas ] || { NV=--nv; nvidia-smi -L;
  ( while true; do echo "$(date +%T) $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader)" >> $PRE.gpu.log; sleep 30; done ) & }
for NODES in ${BUDGETS//,/ }; do
  OUT=${PRE}_n$NODES; mkdir -p $OUT; echo "$(date +%T) $SLURM_JOB_ID start n=$NODES" >> $PRE.gpu.log
  live=" $(squeue -u $USER -h -t R -o %A | tr '\n' ' ') "
  for k in $OUT/*.lock; do [ -e "$k" ] || continue; j=$(cat $k)
    { [ "$j" = "$SLURM_JOB_ID" ] || [[ "$live" != *" $j "* ]]; } && rm -f $k; done
  apptainer exec $NV $L/lc0.sif env JOB=$SLURM_JOB_ID KERN=$KERN LC0_CMD="lc0 $OPTS" \
    python3 $RUN_ROOT/code/rebuttal/lc0/lc0_worker.py $NODES $IN $OUT $NPROC ${6:-}
done
