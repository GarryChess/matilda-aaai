#!/bin/bash
# Replication (rp_): runs rp_driver.sh for one split as a preemptible, requeued cluster job (1 CPU),
# so a login-node or network outage cannot stop the chain; on requeue it resumes from the last
# completed stage (see rp_driver.sh).
#   sbatch <flags> --job-name=rp_driver_<split> rebuttal/replication/rp_driver.sbatch <split> <months csv>
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=48:00:00
#SBATCH --output=logs/rp/%x-%j.out
cd $RUN_ROOT/code
echo "driver restart=${SLURM_RESTART_COUNT:-0} on $(hostname) at $(date)"
exec bash rebuttal/replication/rp_driver.sh "$@"
