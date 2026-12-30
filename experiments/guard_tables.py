"""Table of models that read the policy. `extra` (needs the datasets) stores the allow-everything reference and group bootstrap intervals; `<output folder>` writes the table."""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parents[1]; D = HERE / "results/dynaguard"; EXTRA = D / "test_extra.json"
MODELS = [("Kev-0.8B", "kev_test_{}_must_not"), ("DynaGuard-1.7B", "test_{}_do_not")]
NEW = lambda R: [r for r in R if r["policy"][:2] != "v0"]

if sys.argv[1] == "extra":
    import guard_eval as E, common, direct_compare as dc
    from ft_data import load
    from policyasguard.policy_cert import gold
    out = dict(allow=[], interval={})
    for c in E.CORPORA:
        *_, g, Y, _ = load(c, test_labels=True); V = dc.versions(); F = common.pack(Y, Y.astype(float)); G = {v: np.asarray(gold(V[v], F)) for v in V}
        out["allow"] += [dict(set=c, policy=v, **x) for v, x in E.measure(np.full((len(g), 5), -1.), Y, g).items()]
        _, inv, n = np.unique(g, return_inverse=True, return_counts=True)
        for m, f in MODELS:
            H = E.actions(np.load(D / f"{f.format(c)}.npz")["scores"] > 0); s = np.bincount(inv, np.mean([H[v] == G[v] for v in V if v[:2] != "v0"], 0) / n[inv]); r = np.random.default_rng(0)
            out["interval"][f"{m}/{c}"] = [100 * float(q) for q in np.percentile([s[r.integers(0, len(s), len(s))].mean() for _ in range(5000)], [2.5, 97.5])]
    EXTRA.write_text(json.dumps(out, indent=1)); print(out["interval"])
else:
    X, G, FT = json.loads(EXTRA.read_text()), json.loads((D / "test_records.json").read_text()), json.loads((HERE / "results/ft/test.json").read_text())
    def cells(sel):
        o = []
        for c in ("thai", "nemotron"):
            R = [r for r in sel if r["set"] == c]; m = lambda Q, f: f"{100 * np.mean([r[f] for r in Q]):.1f}"
            o += [m([r for r in R if r["policy"][:2] == "v0"], "correct")] + [m(NEW(R), f) for f in ("correct", "under", "over")]
        return " & ".join(o)
    L = [r"\begin{tabular}{lrrrrrrrr}", r"\toprule", r" & \multicolumn{4}{c}{Thai} & \multicolumn{4}{c}{Nemotron} \\", r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
         r" & v0 & \multicolumn{3}{c}{After a change} & v0 & \multicolumn{3}{c}{After a change} \\", r"\cmidrule(lr){3-5}\cmidrule(lr){7-9}", r"Detector & Correct & Correct & Under & Over & Correct & Correct & Under & Over \\", r"\midrule",
         rf"None (allow every request) & {cells(X['allow'])} \\", r"\midrule", r"\multicolumn{9}{l}{\emph{Used as released}} \\"]
    L += [rf"{m} & {cells([r for r in G if r['model'] == m])} \\" for m, _ in MODELS]
    for st, t in (("frozen", "Released encoder, classifiers fitted to our data"), ("tuned", "Encoder and classifiers trained on our data")):
        L += [r"\midrule", rf"\multicolumn{{9}}{{l}}{{\emph{{{t}}}}} \\"]
        L += [rf"{n} & {cells([r for r in FT if (r['stage'], r['rows'], r['det'], r['arm']) == (st, 'all', d, 'facts_rules')])} \\" for d, n in (("e5", "E5 small"), ("distilmbert", "DistilBERT"), ("mmbert", "mmBERT small"))]
    p = Path(sys.argv[1]); p.mkdir(exist_ok=True, parents=True); (p / "table_guards.tex").write_text("\n".join(L + [r"\bottomrule", r"\end{tabular}"]) + "\n"); print("\n".join(L))
