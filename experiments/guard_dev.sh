#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
root=$PWD
kev="${KEV_DIR:-$root/../external/kev}"
out="$root/results/dynaguard"
for py in "$root/.venv/bin/python" "$kev/.venv/bin/python"; do
    [[ -x "$py" ]] || { echo "Missing Python environment at $py. See REPRODUCIBILITY.md." >&2; exit 1; }
done
for corpus in thai nemotron; do
    for wording in must_not do_not guard; do
        file="$out/kev_in_dev_${corpus}_$wording.json"
        [[ -f "$file" ]] || { echo "Run python experiments/guard_eval.py export 150 first." >&2; exit 1; }
    done
done
for wording in must_not do_not guard; do
    .venv/bin/python experiments/guard_dynaguard.py dev "$wording" 150
done
for corpus in thai nemotron; do
    for wording in must_not do_not guard; do
        stem="dev_${corpus}_$wording"
        [[ ! -f "$out/kev_$stem.npz" ]] || continue
        (cd "$kev" && .venv/bin/python "$root/experiments/guard_kev.py" "$out/kev_in_$stem.json" "$out/kev_$stem.npz")
    done
done
.venv/bin/python experiments/guard_eval.py dev
