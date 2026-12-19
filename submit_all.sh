#!/bin/bash
set -euo pipefail

if [ "$#" -ne 1 ] || [ ! -f "$1" ]; then
  echo "usage: bash submit_all.sh <yaml>" >&2
  exit 1
fi
CONFIG="$(readlink -f "$1")"
REPO="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
cd "$REPO"
mkdir -p logs/out logs/err

mapfile -t PLAN < <(python3 paths.py plan "$CONFIG")
if [ "${#PLAN[@]}" -eq 0 ]; then
  echo "No runs found in $CONFIG" >&2
  exit 1
fi

n_patch=0
n_reft=0
n_judge=0
for line in "${PLAN[@]}"; do
  read -r seed component scope source base single need_patch need_reft <<< "$line"
  exports="ALL,SEED=$seed,COMPONENT=$component,SCOPE=$scope,SOURCE=$source,BASE=$base,SINGLE_TOKEN=$single"
  tag="$component-$scope"
  if [ "$single" = "true" ]; then
    tag="$tag-single"
  fi
  label="$source $component/$scope seed $seed"

  dependency=()
  if [ "$need_patch" = "1" ]; then
    patch_id="$(sbatch --parsable --export="$exports" --job-name="patching-$tag-s$seed" run_patching.sh "$CONFIG")"
    dependency=(--dependency="afterok:$patch_id")
    n_patch=$((n_patch + 1))
  fi

  if [ "$need_reft" = "1" ]; then
    reft_id="$(sbatch --parsable "${dependency[@]}" --export="$exports" --job-name="pyreft-$tag-s$seed" run_pyreft.sh "$CONFIG")"
    n_reft=$((n_reft + 1))
    if [ "$single" != "true" ]; then
      judge_id="$(sbatch --parsable --dependency="afterany:$reft_id" --export="$exports" --job-name="judging-$tag-s$seed" run_judging.sh "$CONFIG")"
      n_judge=$((n_judge + 1))
    fi
    echo "$label: patching ${patch_id:-done} -> pyreft $reft_id -> judging ${judge_id:-none (single token)}"
  else
    echo "$label: all ReFT outputs exist, nothing to submit"
  fi
  unset patch_id judge_id
done

echo "submitted $n_patch patching, $n_reft ReFT and $n_judge judging jobs"
if [ "$n_judge" -eq 0 ]; then
  echo "no judging submitted; to judge existing long-form outputs: sbatch run_judging.sh $CONFIG"
fi
