#!/bin/bash
# Random-restart search for ISS: greedy2 (noisy) + endgame, many seeds.
cd "$(dirname "$0")/.."
PY="/c/Users/Public/ProgrammableCubes/.venv/Scripts/python.exe"
W=$1; START=$2; N=$3; NOISE=${4:-1.5}
for s in $(seq $START $W $((START+N-1))); do
  "$PY" planner/greedy2.py --problem ISS --noise $NOISE --seed $s --out results/iss_runs/g_$s.npy > results/iss_runs/g_$s.log 2>&1 || continue
  "$PY" planner/endgame.py --problem ISS --inp results/iss_runs/g_$s.npy --out results/iss_runs/e_$s.npy --pair --pair-time 120 --dig-time 30 --seed $s > results/iss_runs/e_$s.log 2>&1
  echo "seed $s: $(grep 'best predicted' results/iss_runs/e_$s.log)"
done
