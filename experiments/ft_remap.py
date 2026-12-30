"""Added after the main results: keep the v0 classifier and rename its output classes where the new action is a function of the v0 action."""
import itertools, json, sys
from pathlib import Path
from common import FACTS, HERE, np

NAMES = {"e5": "E5 small", "distilmbert": "DistilBERT", "mmbert": "mmBERT small"}


def table(out):
    """Table from the stored records: `ft_remap.py table <folder>`."""
    R = json.loads((HERE / "results/ft/remap.json").read_text()); V0 = R[0]["policy"]
    T = [r for r in json.loads((HERE / "results/ft/test.json").read_text()) if r["stage"] == "tuned" and r["rows"] == "all"]
    L = [r"\begin{tabular}{llrrrrrrrrr}", r"\toprule", r" & & \multicolumn{3}{c}{v2, v5} & \multicolumn{3}{c}{v1, v3, v4} & \multicolumn{3}{c}{v1--v5} \\",
         r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-11}", r"Corpus & Encoder & Renamed & Facts & Refit & Direct & Facts & Refit & Renamed & Facts & Refit \\", r"\midrule"]
    for c, cn in (("thai", "Thai"), ("nemotron", "Nemotron")):
        for m, mn in NAMES.items():
            x = [r for r in R if (r["set"], r["det"]) == (c, m) and r["policy"] != V0]; yes = {r["policy"] for r in x if r["mapped"]}; every = {r["policy"] for r in x}; row = []
            for P, k in ((yes, "remap"), (every - yes, "keep"), (every, "remap")):
                v = [100 * np.mean([r[k] for r in x if r["policy"] in P])]
                for a in ("facts_rules", "direct_refit"):
                    q = [r["correct"] for r in T if (r["set"], r["det"], r["arm"]) == (c, m, a) and r["policy"] in P]; v.append(100 * np.mean(q) if q else None)
                print(cn, mn, sorted(P)[0][:2], "facts minus direct %.2f" % (v[1] - v[0])); row += ["--" if z is None else f"{z:.1f}" for z in v]
            L.append(f"{cn} & {mn} & " + " & ".join(row) + r" \\")
        L.append(r"\midrule" if c == "thai" else r"\bottomrule")
    Path(out).mkdir(exist_ok=True, parents=True); (Path(out) / "table_renamed.tex").write_text("\n".join(L + [r"\end{tabular}"]) + "\n")


if __name__ == "__main__":
    if sys.argv[1:2] == ["table"]:
        table(sys.argv[2]); raise SystemExit
    import common, direct_compare as dc
    from ft_compare import V0, tuned
    from ft_data import SEEDS, load
    from policyasguard.policy_cert import gold
    V = dc.versions(); W = np.array(list(itertools.product([False, True], repeat=len(FACTS)))); D = common.pack(W, W.astype(float))
    A = {v: np.asarray(gold(p, D)) for v, p in V.items()}; maps = {}
    for v in V:                                     # an output map exists if every v0 action leads to one new action
        s = {int(a): set(A[v][A[V0] == a].tolist()) for a in np.unique(A[V0])}
        if all(len(x) == 1 for x in s.values()):
            maps[v] = {a: x.pop() for a, x in s.items()}
    print("output maps", maps); R = []
    for c in ("thai", "nemotron"):
        text, _, _, tt, tg, tY, _ = load(c, test_labels=True); n = len(text); E = common.pack(tY, tY.astype(float)); G = {v: np.asarray(gold(p, E)) for v, p in V.items()}
        _, inv, size = np.unique(tg, return_inverse=True, return_counts=True); w = 1 / size[inv]; w = w / w.sum()
        for m in ("e5", "distilmbert", "mmbert"):
            for s in SEEDS:
                h = tuned(m, c, s)[0][V0][n:].argmax(1)
                for v in V:
                    q = np.array([maps[v].get(int(a), int(a)) for a in h]) if v in maps else h
                    R.append(dict(set=c, det=m, seed=s, policy=v, mapped=v in maps, keep=float(w[h == G[v]].sum()), remap=float(w[q == G[v]].sum())))
    (HERE / "results/ft/remap.json").write_text(json.dumps(R))
    T = [r for r in json.loads((HERE / "results/ft/test.json").read_text()) if r["stage"] == "tuned" and r["rows"] == "all"]
    d = max(abs(r["keep"] - next(t["correct"] for t in T if (t["set"], t["det"], t["seed"], t["policy"], t["arm"]) == (r["set"], r["det"], r["seed"], r["policy"], "direct_keep"))) for r in R)
    print("max difference from the recorded results", d)
    for c, m in itertools.product(("thai", "nemotron"), ("e5", "distilmbert", "mmbert")):
        x = [r for r in R if (r["set"], r["det"]) == (c, m) and r["policy"] != V0]; f = lambda P, k: 100 * np.mean([r[k] for r in x if r["policy"] in P])
        t = lambda P, a: 100 * np.mean([r["correct"] for r in T if (r["set"], r["det"], r["arm"]) == (c, m, a) and r["policy"] in P] or [np.nan])
        L = [v for v in V if v != V0]; Y = [v for v in maps if v != V0]; N = [v for v in L if v not in maps]
        print(c, m, "v1-v5: keep %.1f remap %.1f facts %.1f refit %.1f" % (f(L, "keep"), f(L, "remap"), t(L, "facts_rules"), t(L, "direct_refit")),
              "| mapped: remap %.1f facts %.1f refit %.1f" % (f(Y, "remap"), t(Y, "facts_rules"), t(Y, "direct_refit")), "| others: keep %.1f facts %.1f refit %.1f" % (f(N, "keep"), t(N, "facts_rules"), t(N, "direct_refit")))
        print("   facts minus remap by split", [round(100 * (np.mean([r["correct"] for r in T if (r["set"], r["det"], r["arm"], r["seed"]) == (c, m, "facts_rules", s) and r["policy"] in L]) - np.mean([r["remap"] for r in x if r["seed"] == s])), 1) for s in SEEDS])
