#!/bin/bash
#SBATCH --job-name=gen_data
#SBATCH --partition=mit_preemptable
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/out/%x-%j.out
#SBATCH --error=logs/err/%x-%j.err
#SBATCH --open-mode=append
#SBATCH --requeue

set -euo pipefail

MODEL_ID="${MODEL_ID:-meta-llama/Llama-3.1-8B-Instruct}"
SOURCE="${SOURCE:-harmful}"
BASE="${BASE:-harmless}"
DATA_DIR="${DATA_DIR:-}"
BATCH_SIZE="${BATCH_SIZE:-16}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-256}"
DEVICE="${DEVICE:-cuda:0}"
VENV="${VENV:-$HOME/orcd/pool/envs/gcm}"
REPO="${REPO:-$HOME/gcm-interp}"

if [ -f "$REPO/.env" ]; then
  while IFS='=' read -r key value || [ -n "$key" ]; do
    key="${key#export }"
    key="$(echo "$key" | xargs)"
    [[ -z "$key" || "$key" == \#* ]] && continue
    value="${value%\"}"; value="${value#\"}"; value="${value%\'}"; value="${value#\'}"
    eval "value=\"$value\""
    if [ -n "$value" ] && [ -z "${!key:-}" ]; then
      export "$key=$value"
    fi
  done < "$REPO/.env"
fi

export HF_HOME="${HF_HOME:-$HOME/orcd/pool/.cache/huggingface}"

if [ -z "${HF_TOKEN:-}" ]; then
  echo "HF_TOKEN is not set. Add it to $REPO/.env as HF_TOKEN=<your token>" >&2
  exit 1
fi

source "$VENV/bin/activate"
cd "$REPO"

echo "host=$(hostname) model=$MODEL_ID task=${SOURCE}/${BASE} data_dir=${DATA_DIR:-$SOURCE} HF_HOME=$HF_HOME"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

python gen_data.py \
  --model_id "$MODEL_ID" \
  --source "$SOURCE" \
  --base "$BASE" \
  ${DATA_DIR:+--data_dir "$DATA_DIR"} \
  --batch_size "$BATCH_SIZE" \
  --max_new_tokens "$MAX_NEW_TOKENS" \
  --device "$DEVICE" \
  --gen_data
