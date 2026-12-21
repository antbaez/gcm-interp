#!/bin/bash
#SBATCH --job-name=pyreft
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

CONFIG="${1:-${CONFIG:-yamls/pyreft-atp.yaml}}"
if [ ! -f "$CONFIG" ]; then
  echo "Config file not found: $CONFIG" >&2
  exit 1
fi
CONFIG="$(readlink -f "$CONFIG")"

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

for required in MODEL_ID SOURCE BASE PATCH_ALGO DEVICE VENV REPO; do
  if [ -z "${!required:-}" ]; then
    echo "Missing '$(echo "$required" | tr '[:upper:]' '[:lower:]')' in $CONFIG" >&2
    exit 1
  fi
done
BATCH_SIZE="${BATCH_SIZE:-1}"
N="${N:-0}"
LOCAL_LAYER="${LOCAL_LAYER:-11}"
EXPERIMENT="${EXPERIMENT:-$(basename "$CONFIG" | sed -E 's/\.ya?ml$//')}"
TOPK_VALS="$(echo "${TOPK_VALS:-}" | tr -d '[],')"
N_VALS="$(echo "${N_VALS:-}" | tr -d '[],')"

CAPTURE="$(echo "${CAPTURE_ACTS:-false}" | tr '[:upper:]' '[:lower:]')"
FEATURE="$(echo "${FEATURE_DIRS:-false}" | tr '[:upper:]' '[:lower:]')"
CAPTURE_LAYERS="$(echo "${CAPTURE_LAYERS:-}" | tr -d '[],')"
[ "$CAPTURE_LAYERS" = "null" ] && CAPTURE_LAYERS=""
CAPTURE_OPTS=(${CAPTURE_LAYERS:+--capture_layers $CAPTURE_LAYERS})
if [ "$(echo "${CAPTURE_PROMPT_ONLY:-false}" | tr '[:upper:]' '[:lower:]')" = "true" ]; then
  CAPTURE_OPTS+=(--capture_prompt_only --eval_split "${EVAL_SPLIT:-test}")
fi
read -ra SEED_LIST <<< "$(echo "${SEEDS:-42}" | tr -d '[],')"
if [ "$PATCH_ALGO" != "random" ] && [ "${#SEED_LIST[@]}" -gt 1 ]; then
  echo "Several seeds are only supported for patch_algo=random; $PATCH_ALGO writes every seed to the same folder." >&2
  exit 1
fi
if [ -z "${SEED:-}" ]; then
  mapfile -t COMBOS < <(python3 "$REPO/paths.py" combos "$CONFIG")
  if [ "${#COMBOS[@]}" -eq 0 ]; then
    echo "No runs found in $CONFIG" >&2
    exit 1
  fi
  if [ -n "${SLURM_JOB_ID:-}" ] && [ "${#COMBOS[@]}" -eq 1 ]; then
    read -r SEED COMPONENT SCOPE SOURCE BASE SINGLE_TOKEN <<< "${COMBOS[0]}"
  fi
fi

if [ -z "${SEED:-}" ]; then
  cd "$REPO"
  for combo in "${COMBOS[@]}"; do
    read -r seed component scope source base single <<< "$combo"
    run_args=(--model_id "$MODEL_ID" --source "$source" --base "$base" --patch_algo "$PATCH_ALGO" --component "$component" --scope "$scope" --local_layer "$LOCAL_LAYER" --experiment "$EXPERIMENT" --seed "$seed")
    single_args=()
    job="pyreft-$component-$scope-s$seed"
    if [ "$single" = "true" ]; then
      single_args=(--single_token)
      job="pyreft-$component-$scope-single-s$seed"
    fi
    label="$source $component/$scope seed $seed"
    if [ "$CAPTURE" = "true" ]; then
      job="acts-${job#pyreft-}"
      status=0
      python3 paths.py missing-acts "${run_args[@]}" "${CAPTURE_OPTS[@]}" ${TOPK_VALS:+--topk_vals $TOPK_VALS} ${N_VALS:+--n_vals $N_VALS} >/dev/null 2>&1 || status=$?
      if [ "$status" -eq 0 ]; then
        echo "$label: all activation files already exist, skipping"
        continue
      elif [ "$status" -eq 2 ]; then
        echo "$label: trained ReFT weights missing, skipping; run sbatch run_pyreft.sh without capture_acts first" >&2
        continue
      fi
    elif [ "$FEATURE" = "true" ]; then
      job="featdirs-${job#pyreft-}"
    elif python3 paths.py missing-gen "${run_args[@]}" "${single_args[@]}" ${TOPK_VALS:+--topk_vals $TOPK_VALS} ${N_VALS:+--n_vals $N_VALS} >/dev/null 2>&1; then
      echo "$label: all ReFT outputs already exist, skipping"
      continue
    fi
    if ! python3 paths.py missing-topk "${run_args[@]}" ${TOPK_VALS:+--topk_vals $TOPK_VALS} >/dev/null 2>&1; then
      echo "$label: top-k CSVs missing, skipping; run patching first: sbatch run_patching.sh $CONFIG" >&2
      continue
    fi
    echo -n "$label: "
    sbatch --export=ALL,SEED="$seed",COMPONENT="$component",SCOPE="$scope",SOURCE="$source",BASE="$base",SINGLE_TOKEN="$single" --job-name="$job" "$REPO/run_pyreft.sh" "$CONFIG"
  done
  exit 0
fi

COMPONENT="${COMPONENT:-heads}"
SCOPE="${SCOPE:-global}"
for value in "$COMPONENT" "$SCOPE" "$SOURCE" "$BASE" "${SINGLE_TOKEN:-false}"; do
  if [[ "$value" == *"["* ]]; then
    echo "$CONFIG lists several runs; submit it without SEED (sbatch run_pyreft.sh $CONFIG) to start one job per run." >&2
    exit 1
  fi
done
SEL_ARGS=(--component "$COMPONENT" --scope "$SCOPE" --local_layer "$LOCAL_LAYER" --experiment "$EXPERIMENT")
SINGLE_ARGS=()
CAPTURE_ARGS=()
if [ "$FEATURE" = "true" ]; then
  CAPTURE_ARGS=(--feature_dirs)
elif [ "$CAPTURE" = "true" ]; then
  CAPTURE_ARGS=(--capture_acts "${CAPTURE_OPTS[@]}")
fi
if [ "${SINGLE_TOKEN:-false}" = "true" ] || [ "${SINGLE_TOKEN:-false}" = "True" ]; then
  SINGLE_ARGS=(--single_token)
fi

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

if [ -z "${HF_TOKEN:-}" ]; then
  echo "HF_TOKEN is not set. Add it to $REPO/.env as HF_TOKEN=<your token>" >&2
  exit 1
fi

source "$VENV/bin/activate"
cd "$REPO"

check_topk() {
  python paths.py missing-topk --model_id "$MODEL_ID" --source "$SOURCE" --base "$BASE" --patch_algo "$PATCH_ALGO" "${SEL_ARGS[@]}" --seed "$SEED" ${TOPK_VALS:+--topk_vals $TOPK_VALS}
}

if ! TOPK_DIR="$(check_topk)"; then
  echo "Run patching first: bash run_patching.sh $CONFIG (for patch_algo=random this only samples heads)." >&2
  exit 1
fi

echo "host=$(hostname) model=$MODEL_ID task=${SOURCE}->${BASE} algo=$PATCH_ALGO experiment=$EXPERIMENT component=$COMPONENT scope=$SCOPE local_layer=$LOCAL_LAYER seed=$SEED HF_HOME=$HF_HOME"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

python run.py \
  --model_id "$MODEL_ID" \
  --batch_size "$BATCH_SIZE" \
  --patch_algo "$PATCH_ALGO" \
  --source "$SOURCE" \
  --base "$BASE" \
  ${JUDGE_ID:+--judge_id "$JUDGE_ID"} \
  --device "$DEVICE" \
  --seed "$SEED" \
  "${SEL_ARGS[@]}" \
  "${SINGLE_ARGS[@]}" \
  "${CAPTURE_ARGS[@]}" \
  --eval_model \
  --eval_test \
  --N "$N" \
  ${TOPK_VALS:+--topk_vals $TOPK_VALS} \
  ${N_VALS:+--n_vals $N_VALS} \
  --pyreft
