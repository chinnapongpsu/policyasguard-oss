#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
root=$PWD
kev="${KEV_DIR:-$root/../external/kev}"
out="$root/results/dynaguard"
mkdir -p "$out"
for corpus in thai nemotron; do
    stem="test_${corpus}_must_not"
    [[ ! -f "$out/kev_$stem.npz" ]] || continue
    [[ -x "$kev/.venv/bin/python" ]] || { echo "Missing Kev environment at $kev. See REPRODUCIBILITY.md." >&2; exit 1; }
    [[ -f "$out/kev_in_$stem.json" ]] || { echo "Run python experiments/guard_eval.py export 150 first." >&2; exit 1; }
    (cd "$kev" && .venv/bin/python "$root/experiments/guard_kev.py" "$out/kev_in_$stem.json" "$out/kev_$stem.npz" >> "$out/test.log" 2>&1)
done
for corpus in thai nemotron; do
    [[ ! -f "$out/test_${corpus}_do_not.npz" ]] || continue
    .venv/bin/python experiments/guard_dynaguard.py test do_not "$corpus" >> "$out/test.log" 2>&1
done
echo "All test scores are ready."
