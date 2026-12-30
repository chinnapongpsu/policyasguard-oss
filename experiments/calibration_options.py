"""Added after review, from stored scores: (1) the direct classifier calibrated for v0 and then remapped (v2, v5), (2) Refit calibrated for each version,
(3) paired differences Facts - Refit for E5 with a bootstrap over test groups, (4) conditional error, flags and weighted truncation.
Usage: calibration_options.py          recompute from the scores and store the records
       calibration_options.py table    summary and LaTeX rows from the stored records only"""
import json, sys
from common import FACTS, HERE, np, one_per_group
OUT = HERE / "results/ft/calibration_options.json"; DET = ("e5", "distilmbert", "mmbert"); Q = ("correct", "under", "over"); REMAP = {"v2": [0, 1, 3, 3], "v5": [0, 1, 1, 3]}


def compute():
    import common, direct_compare as dc
    from ft_data import SEEDS, load
    from policyasguard.fact_cert import certify_facts
    from policyasguard.lang import decide
    from policyasguard.policy_cert import estimate, gold
    V = dc.versions(); K = {v[:2]: v for v in V}; g_ = lambda v, Y: np.asarray(gold(V[K[v]], common.pack(Y, Y.astype(float)))); R, G, C = [], {}, {}
    for c in ("thai", "nemotron"):
        _, g, Y, tt, tg, tY, split = load(c, test_labels=True); u, inv, n = np.unique(tg, return_inverse=True, return_counts=True); w = 1 / n[inv] / len(u); T = {v: g_(v, tY) for v in K}; D = {v: [] for v in K if v != "v0"}
        for d in DET:
            cut = np.load(HERE / f"results/ft/truncated_{d}_{c}.npy"); C[f"{c}/{d}"] = [float(cut.mean()), float(w[cut].sum())]
            for s in SEEDS:
                z = lambda t: np.load(HERE / f"results/ft/{d}_{c}_{t}/{s}.npz"); _, opt, cal, _ = split(g, s); oc = np.r_[one_per_group(opt, g, s), cal]; q = z(K["v0"]); f = z("facts")
                add = lambda v, arm, h, **k: R.append(dict(set=c, det=d, seed=s, policy=v, arm=arm, correct=float(w[h == T[v]].sum()), under=float(w[h < T[v]].sum()), over=float(w[h > T[v]].sum()), **k))
                m = dc.calibrate_direct(q["scores"][oc], g_("v0", Y)[oc]); a = np.full(len(tt), 3) if m is None else dc.strict(q["test_scores"], m); th = certify_facts(common.pack(Y[oc], f["scores"][oc]), FACTS, .05, .05).thresholds
                for v in K:
                    lo, hi = decide(V[K[v]], estimate(V[K[v]], common.pack(tY, f["test_scores"]), th)); add(v, "facts_cal", hi, flag=float(w[lo != hi].sum()))
                    if v in REMAP: add(v, "remap_cal", np.array(REMAP[v])[a])
                    if d == "e5" and v != "v0":
                        r = q["test_scores"][:, [0, 2, 1, 3]] if v == "v5" else z(K[v])["test_scores"]; x = decide(V[K[v]], estimate(V[K[v]], common.pack(tY, f["test_scores"]), dc.HALF))[1]
                        D[v].append(np.bincount(inv, weights=((x == T[v]) * 1. - (r.argmax(1) == T[v])) / n[inv]))
        G[c] = {v: np.mean(x, 0).round(6).tolist() for v, x in D.items()}
    R += [dict(set=r["set"], det=r["det"], seed=r["seed"], policy=r["policy"][:2], arm="refit_cal", **{k: r[k] for k in Q}) for r in json.loads((HERE / "results/ft/test.json").read_text())
          if r["stage"] == "tuned" and r["rows"] == "all" and r["arm"] == "direct_refit_cal" and r["policy"][:2] != "v0"]
    OUT.write_text(json.dumps(dict(records=R, truncated=C, paired=G)))


if len(sys.argv) < 2: compute()
O = json.loads(OUT.read_text()); R = O["records"]; ALL = ("v1", "v2", "v3", "v4", "v5")
def cell(c, d, arm, P):
    x = [r for r in R if (r["set"], r["det"], r["arm"]) == (c, d, arm) and r["policy"] in P]; S = sorted({r["seed"] for r in x}); assert len(x) == len(S) * len(P)
    return [f"{100*np.mean([r[q] for r in x]):.1f}" for q in Q] + [f"{sum(any(r['under'] > .05 for r in x if r['seed'] == s) for s in S)}/{len(S)}"]
for d in DET:
    for arm, P in (("remap_cal", ("v2", "v5")), ("facts_cal", ("v2", "v5")), ("refit_cal", ALL), ("facts_cal", ALL)):
        if arm != "refit_cal" or d == "e5": print(d, arm, "/".join(P), " & ".join(cell("thai", d, arm, P) + cell("nemotron", d, arm, P)))
for c in ("thai", "nemotron"):
    print(c, "flagged, E5, v1-v5: %.1f" % (100 * np.mean([r["flag"] for r in R if (r["set"], r["det"], r["arm"]) == (c, "e5", "facts_cal") and r["policy"] in ALL])))
    for P in (ALL, ("v1", "v3", "v4")):
        x = np.mean([O["paired"][c][v] for v in P], 0); b = x[np.random.default_rng(0).integers(0, len(x), (10000, len(x)))].mean(1)
        print(c, "/".join(P), "Facts - Refit %.2f [%.2f, %.2f] groups %d" % (100 * x.mean(), *100 * np.percentile(b, [2.5, 97.5]), len(x)))
print("truncated: share of texts, share of evaluation weight", {k: [round(100 * y, 1) for y in v] for k, v in O["truncated"].items()})
for m in DET:
    f = "final_test_records.json" if m == "e5" else f"models/{m}_thai_test_records.json"; x = json.loads((HERE / "results" / f).read_text()); x = x if isinstance(x, list) else x["policies"]
    x = [r["cond"] for r in x if r["arm"] == "fact0.05_opt+cal" and r["det"] == ("encoder" if m == "e5" else m)]; print(m, "35 policies, source shift, error among protected requests: mean %.1f max %.1f, n %d" % (100 * np.mean(x), 100 * max(x), len(x)))
