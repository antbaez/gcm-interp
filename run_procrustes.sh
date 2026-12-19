#!/bin/bash
#SBATCH --job-name=procrustes
#SBATCH --partition=mit_normal
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=logs/out/%x-%j.out
#SBATCH --error=logs/err/%x-%j.err

set -euo pipefail

REPO="${REPO:-$HOME/gcm-interp}"
VENV="${VENV:-$HOME/orcd/pool/envs/gcm}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

source "$VENV/bin/activate"
cd "$REPO"
if [ "$#" -eq 0 ]; then
  set -- --layers $(seq 11 31)
fi
python -u analysis/procrustes.py --workers "${SLURM_CPUS_PER_TASK:-1}" "$@"
