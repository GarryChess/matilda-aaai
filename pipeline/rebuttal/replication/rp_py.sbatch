#!/bin/bash
# Replication (rp_): run one rp_ python step on a preemptible CPU node (select / lists / checksums /
# analyze are single-process and memory-heavy, so they do not run on the login node).
#   sbatch $F --job-name=rp_select rebuttal/replication/rp_py.sbatch rebuttal/replication/rp_select.py
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=08:00:00
#SBATCH --output=logs/rp/%x-%j.out
cd $RUN_ROOT/code
export PYTHONUNBUFFERED=1
../env/venv/bin/python "$@"
