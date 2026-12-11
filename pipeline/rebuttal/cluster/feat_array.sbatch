#!/bin/bash
# Maia-3 re-featurization (hi3k_*, lostyle_*): element k runs list lines [k*CPUS, (k+1)*CPUS),
# one featurize_fix.py per CPU; finished shards are skipped, so requeues redo only lost ones.
#   sbatch --array=0-N rebuttal/cluster/feat_array.sbatch <list: "parquet out.npz mask.npy" per line>
#SBATCH --job-name=mr-m3fix
##SBATCH --account=<SLURM_ACCOUNT>   # placeholder: pass --account=$SLURM_ACCOUNT to sbatch
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --requeue
##SBATCH --comment=<PREEMPT_COMMENT>   # placeholder: site-specific, pass --comment=$PREEMPT_COMMENT
#SBATCH --output=logs/m3fix/%x-%A_%a.out
R=$RUN_ROOT
cd $R/code
export HF_HOME=$R/env/hf_maia HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH=$R/env/maia_venv/site:$R/code/lib:$R/env/hf_site
n=$SLURM_CPUS_PER_TASK
sed -n "$((SLURM_ARRAY_TASK_ID * n + 1)),$(((SLURM_ARRAY_TASK_ID + 1) * n))p" "$1" |
  xargs -P "$n" -L 1 bash -c '[ -f "$1" ] || '"$R"'/env/venv/bin/python rebuttal/featurize_fix.py "$0" "$1" "$2"'
echo "element $SLURM_ARRAY_TASK_ID done at $(date)"
