#!/usr/bin/env bash
# Evaluate Study 2 models on the validation seeds 21000-21199 in all three evaluation modes (docs/STUDY2_PROTOCOL.md).
# Usage (from 3_code/): bash outputs/study2/run_validation.sh <label> "<model pattern>" ["<model pattern>" ...]
set -euo pipefail
label=$1; shift
for mode in "allow random" "mask random" "mask heuristic"; do
  set -- "$@"
  read -r untried unseen <<< "$mode"
  out="outputs/study2/validation/${label}_${untried}_${unseen}"
  [ -f "$out/episodes.csv" ] && continue
  python -m smartwater.evaluate --config configs/study2.json --scenario all --episodes 200 --seed-start 21000 \
    --models "$@" --untried "$untried" --unseen "$unseen" --out "$out" --no-traces > /dev/null &
done
wait
