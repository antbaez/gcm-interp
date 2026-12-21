#!/bin/bash
#SBATCH --job-name=judging
#SBATCH --partition=mit_preemptable
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/out/%x-%j.out
#SBATCH --error=logs/err/%x-%j.err
#SBATCH --open-mode=append
#SBATCH --requeue

set -euo pipefail

if [ "$#" -eq 0 ]; then
  set -- yamls/pyreft-atp.yaml yamls/pyreft-random.yaml
fi
for cfg in "$@"; do
  if [ ! -f "$cfg" ]; then
    echo "Config file not found: $cfg" >&2
    exit 1
  fi
done
CONFIG="$1"

while IFS= read -r line || [ -n "$line" ]; do
  line="${line%%#*}"
  [[ "$line" != *:* ]] && continue
  key="$(echo "${line%%:*}" | xargs)"
  value="$(echo "${line#*:}" | xargs)"
  [ -z "$key" ] && continue
  var="$(echo "$key" | tr '[:lower:]' '[:upper:]')"
  value="${value/#\~/$HOME}"
  if [ -z "${!var:-}" ]; then
    printf -v "$var" '%s' "$value"
  fi
done < "$CONFIG"

for required in VENV REPO; do
  if [ -z "${!required:-}" ]; then
    echo "Missing '$(echo "$required" | tr '[:upper:]' '[:lower:]')' in $CONFIG" >&2
    exit 1
  fi
done
JUDGE_VENV="${JUDGE_VENV:-$VENV}"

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
export UV_CACHE_DIR="${UV_CACHE_DIR:-$HOME/orcd/pool/.cache/uv}"

source "$JUDGE_VENV/bin/activate"
cd "$REPO"

if ! python -c "import vllm" 2>/dev/null; then
  echo "vllm is not importable in $JUDGE_VENV; set judge_venv in $CONFIG to an environment with vllm." >&2
  exit 1
fi

echo "host=$(hostname) configs=$* venv=$JUDGE_VENV seed=${SEED:-all} component=${COMPONENT:-all} scope=${SCOPE:-all} source=${SOURCE:-all} HF_HOME=$HF_HOME"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

FILTER_ARGS=()
if [ -n "${SEED:-}" ]; then
  FILTER_ARGS=(--seed "$SEED" --component "$COMPONENT" --scope "$SCOPE" --source "$SOURCE")
fi

python run_judging.py "$@" "${FILTER_ARGS[@]}"
