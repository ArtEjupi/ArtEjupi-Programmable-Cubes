#!/bin/bash
# Random-restart search: greedy2 (noisy) + endgame for many seeds.
# usage: [RELEASE=0] [DIG_TIME=s] scripts/search.sh PROBLEM STEP START N NOISE PAIR_TIME [INIT_CHROMOSOME INIT_CMDS]
# The same script is used for ISS, JWST and Enterprise.
cd "$(dirname "$0")/.."
PY="${PYTHON:-python}"   # override with PYTHON=/path/to/python
P=$1; W=$2; START=$3; N=$4; NOISE=${5:-1.5}; PT=${6:-600}; INIT=${7:-}; INITC=${8:-0}
EXTRA=""; [ -n "$INIT" ] && EXTRA="--init $INIT --init-cmds $INITC"
REL="--release"; [ "${RELEASE:-1}" = "0" ] && REL=""   # RELEASE=0 disables bridge release
DIG=${DIG_TIME:-60}
D=results/runs_$P; mkdir -p $D
for s in $(seq $START $W $((START+N-1))); do
  "$PY" planner/greedy2.py --problem $P --noise $NOISE --seed $s $EXTRA --out $D/g_$s.npy > $D/g_$s.log 2>&1 || continue
  "$PY" planner/endgame.py --problem $P --inp $D/g_$s.npy --out $D/e_$s.npy $REL --pair --pair-time $PT --dig-time $DIG --seed $s > $D/e_$s.log 2>&1
  echo "seed $s: $(grep 'best predicted' $D/e_$s.log) | greedy: $(grep 'best predicted' $D/g_$s.log)"
done
