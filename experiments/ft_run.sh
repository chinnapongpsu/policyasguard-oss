#!/bin/bash
# Resumable: finished runs are skipped. Order: the main contrast first (facts and v0), then E5 refitted for each later version.
cd "$(dirname "$0")/.." || exit 1
export HF_HUB_OFFLINE=1; mkdir -p results/ft
run() { local f=results/ft/$1_$2_$3/$4.npz; [ -f "$f" ] && return
  .venv/bin/python experiments/ft_encoder.py $1 $2 $3 $4 >> results/ft/train.log 2>&1 || { sleep 20; .venv/bin/python experiments/ft_encoder.py $1 $2 $3 $4 >> results/ft/train.log 2>&1; }
  [ -f "$f" ] || { echo "FAILED $*"; exit 1; }; }
for s in 5 6 7 8 9; do for c in thai nemotron; do for m in e5 distilmbert mmbert; do for t in facts v0_sensitive_local; do run $m $c $t $s; done; done; done; done
echo "main contrast done $(date)" >> results/ft/train.log
for s in 5 6 7 8 9; do for c in thai nemotron; do for t in v1_adequacy_lost v2_sensitive_blocked v3_identifiers_local v4_linked_person_local; do run e5 $c $t $s; done; done; done
echo all done
