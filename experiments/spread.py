"""Spread across splits for the results tables: standard deviation (n-1) of the per-split means, from stored records. No model is run."""
import json, sys
import numpy as np
from common import HERE
V = ["v1_adequacy_lost", "v2_sensitive_blocked", "v3_identifiers_local", "v4_linked_person_local", "v5_safeguards_signed"]; V0 = "v0_sensitive_local"
R = [r for r in json.loads((HERE / "results/ft/test.json").read_text()) if r["rows"] == "all"]
I = {(r["stage"], r["set"], r["det"], r["arm"], r["policy"], r["seed"]): r for r in R}; assert len(I) == len(R)
seeds = sorted({r["seed"] for r in R})
def per(st, c, d, arm, q, pol=V): return np.array([100 * np.mean([I[st, c, d, arm, p, s][q] for p in pol]) for s in seeds])
f = lambda a: f"{a.mean():.1f} ({a.std(ddof=1):.1f})"
print("Correct after change; under after change; drift: mean (SD), five splits")
for c in ("thai", "nemotron"):
    for d in ("e5", "distilmbert", "mmbert"):
        for st in ("frozen", "tuned"):
            o = [f"{c:9}{d:12}{st:7}"]
            for arm in ("direct_keep", "facts_rules", "direct_refit"):
                if (st, c, d, arm, V[0], seeds[0]) in I:
                    a = per(st, c, d, arm, "correct"); o.append(f"{arm} {f(a)} u {f(per(st, c, d, arm, 'under'))} drift {f(per(st, c, d, arm, 'correct', [V0]) - a)}")
            print(" | ".join(o))
print("Facts minus Refit, fine-tuned E5, paired by split")
for c in ("thai", "nemotron"):
    for n, pol in [("mean", V)] + [(p[:2], [p]) for p in V]:
        x = per("tuned", c, "e5", "facts_rules", "correct", pol) - per("tuned", c, "e5", "direct_refit", "correct", pol); print(c, n, f(x), "splits:", np.round(x, 1).tolist())
M = json.loads((HERE / "results/ft/margin_per_fact.json").read_text())
print("Calibration study, border versions, held-out groups")
for d in ("e5", "distilmbert", "mmbert"):
    for arm in ("none", "common", "common_cal", "per_fact", "scaled"):
        for st in ("border/heldout", "35/shift"):
            if d == "e5" and st == "35/shift": continue          # E5 results for this set are in results/final_test_records.json
            g = lambda q: np.array([100 * np.mean([r[q] for r in M if r["study"] == "calibration" and r["det"] == d and r["arm"] == arm and r["set"] == st and r["seed"] == s and not r["policy"].startswith("v0")]) for s in range(5, 15)])
            if np.isfinite(g("over")).all(): print(d, arm, st, "correct", f(g("correct")), "under", f(g("under")), "over", f(g("over")))
