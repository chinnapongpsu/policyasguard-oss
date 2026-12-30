"""Statistics of the 35-policy analysis with E5."""
import json
from common import HERE, np
OUT = HERE / "generated"
ARMS = [("fixed", "Fixed 0.5"), ("per_label", "Per-label quantile"), ("stale_joint", "Stale policy"), ("recert_joint", "Policy-specific"),
        ("recert_all_joint_opt+cal", "Policy-specific (joint)"), ("fact0.05_opt+cal", "Fact-level")]
sel = json.loads((HERE / "results/round2_records.json").read_text())
tst = json.loads((HERE / "results/final_test_records.json").read_text())
sets = {"same": [r for r in sel if 5 <= r["seed"] <= 14], "shift": tst}


def stat(R, det, arm):
    x = [r for r in R if r["det"] == det and r["arm"] == arm]
    s = sorted({r["seed"] for r in x})
    fail = sum(any(r["joint"] > .05 for r in x if r["seed"] == q) for q in s)
    return dict(n=len(s), fail=fail, wfail=sum(next(r["W"] for r in x if r["seed"] == q) > .05 for q in s), joint=np.mean([r["joint"] for r in x]),
                cond=np.mean([r["cond"] for r in x]), cond_over=np.mean([r["cond"] > .05 for r in x]), over=np.mean([r["over"] for r in x]),
                over_by_seed=[float(np.mean([r["over"] for r in x if r["seed"] == q])) for q in s])


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    p = lambda v: f"{100 * v:.1f}"
    for key, R in sets.items():
        L = [r"\begin{tabular}{llrrrr}", r"\toprule", r"Detector & Method & Joint fail. & Under (all) & Under (prot.) & Over-restr. \\", r"\midrule"]
        for det, dn in (("encoder", "E5 small"), ("tfidf", "TF--IDF")):
            for arm, name in ARMS:
                s = stat(R, det, arm)
                L.append(f"{dn} & {name} & {s['fail']}/{s['n']} & {p(s['joint'])} & {p(s['cond'])} & {p(s['over'])} \\\\")
            L.append(r"\midrule" if det == "encoder" else r"\bottomrule")
        (OUT / f"table_{key}.tex").write_text("\n".join(L + [r"\end{tabular}"]) + "\n")
    t = json.loads((HERE / "results/final_test.json").read_text())["test"]
    mac = {"TestRows": t["rows"], "TestTemplates": t["templates"]}
    for key, k in (("same", "Same"), ("shift", "Shift")):
        for det, d in (("encoder", "Enc"), ("tfidf", "Tf")):
            for arm, a in (("stale_joint", "Stale"), ("recert_all_joint_opt+cal", "All"), ("fact0.05_opt+cal", "Fact"), ("per_label", "Quant"), ("recert_joint", "Each"), ("fact0.025_opt+cal", "Strict")):
                s = stat(sets[key], det, arm)
                mac[f"{k}{d}{a}Fail"], mac[f"{k}{d}{a}Over"], mac[f"{k}{d}{a}CondOver"] = f"{s['fail']}/{s['n']}", p(s["over"]), p(s["cond_over"])
                if a == "Fact":
                    mac[f"{k}{d}FactW"] = f"{s['wfail']}/{s['n']}"
    (OUT / "numbers.tex").write_text("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in mac.items()))
    for key, R in sets.items():
        for det in ("encoder", "tfidf"):
            for arm in [a for a, _ in ARMS] + ["fact0.05", "fact0.025_opt+cal", "stale_cond"]:
                s = stat(R, det, arm)
                print(f"{key:6}{det:8}{arm:26} fail {s['fail']}/{s['n']} W>5% {s['wfail']} joint {p(s['joint'])} cond {p(s['cond'])} cond>5% {p(s['cond_over'])} over {p(s['over'])}")
            f, a = (stat(R, det, x)["over_by_seed"] for x in ("fact0.05_opt+cal", "recert_all_joint_opt+cal"))
            print("   fact minus per-policy-all over-protection by split", np.round(100 * (np.array(f) - np.array(a)), 1))
