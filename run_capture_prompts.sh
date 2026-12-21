#!/bin/bash
#SBATCH --job-name=prompt-acts
#SBATCH --partition=mit_preemptable
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=logs/out/%x-%j.out
#SBATCH --error=logs/err/%x-%j.err
#SBATCH --open-mode=append
#SBATCH --requeue

set -euo pipefail

REPO="${REPO:-$HOME/gcm-interp}"
VENV="${VENV:-$HOME/orcd/pool/envs/gcm}"

source "$VENV/bin/activate"
cd "$REPO"
python -u capture_prompt_acts.py "$@"
