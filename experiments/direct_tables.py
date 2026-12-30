"""Write the tables of the governance article from saved records. Usage: direct_tables.py [output folder]."""
import json, sys
from pathlib import Path
from common import HERE, np
from make_tables import sets, stat
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "generated"
ENC = [("e5", "E5 small"), ("distilmbert", "DistilBERT"), ("mmbert", "mmBERT small")]
NAMES = {"v0_sensitive_local": "v0 Original", "v1_adequacy_lost": "v1 All personal data local", "v2_sensitive_blocked": "v2 Sensitive data blocked",
         "v3_identifiers_local": "v3 Identifiers and finance local", "v4_linked_person_local": "v4 Name co-occurrence", "v5_safeguards_signed": "v5 Transfer check"}
V0, NEW = "v0_sensitive_local", [v for v in NAMES if v[:2] != "v0"]


def mean(R, field, **k):
    ps = k.pop("policies"); x = [r[field] for r in R if r["policy"] in ps and all(r[a] == b for a, b in k.items())]
    return 100 * float(np.mean(x))


def write(name, rows):
    OUT.mkdir(parents=True, exist_ok=True); (OUT / f"{name}.tex").write_text("\n".join(rows) + "\n"); print(name); print("\n".join(rows))


def main():
    D = {(c, w): json.loads((HERE / f"results/direct/{c}_{w}.json").read_text())["records"] for c in ("thai", "nemotron") for w in ("pool", "test")}
    for w, name in (("test", "table_change"), ("pool", "table_change_heldout")):
        L = [r"\begin{tabular}{llrrrrrrrr}", r"\toprule", r" & & \multicolumn{2}{c}{Original policy} & \multicolumn{3}{c}{After a change} & \multicolumn{3}{c}{After a change} \\",
             r" & & \multicolumn{2}{c}{Correct} & \multicolumn{3}{c}{Correct} & \multicolumn{3}{c}{Under-enforced} \\", r"\cmidrule(lr){3-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}",
             r"Corpus & Encoder & Direct & Facts & Direct & Facts & Refit & Direct & Facts & Refit \\", r"\midrule"]
        for c, cn in (("thai", "Thai"), ("nemotron", "Nemotron")):
            for d, dn in ENC:
                m = lambda f, a, p: f"{mean(D[c, w], f, det=d, arm=a, policies=p):.1f}"
                L.append(" & ".join([cn, dn, m("correct", "direct_keep", [V0]), m("correct", "facts_rules", [V0]), *(m(f, a, NEW) for f in ("correct", "under") for a in ("direct_keep", "facts_rules", "direct_refit"))]) + r" \\")
            L.append(r"\midrule" if c == "thai" else r"\bottomrule")
        write(name, L + [r"\end{tabular}"])
    L = [r"\begin{tabular}{lrrrrrr}", r"\toprule", r" & \multicolumn{3}{c}{Thai} & \multicolumn{3}{c}{Nemotron} \\", r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}", r"Policy version & Direct & Facts & Refit & Direct & Facts & Refit \\", r"\midrule"]
    for v, n in NAMES.items():
        L.append(" & ".join([n, *(f"{mean(D[c, 'test'], 'correct', arm=a, policies=[v]):.1f}" for c in ("thai", "nemotron") for a in ("direct_keep", "facts_rules", "direct_refit"))]) + r" \\")
    write("table_versions", L + [r"\bottomrule", r"\end{tabular}"])
    F = json.loads((HERE / "results/direct/finetuned_thai.json").read_text())
    L = [r"\begin{tabular}{llrrrr}", r"\toprule", r"Encoder & Margin & Correct & Under & Over & Fail. \\", r"\midrule"]
    for i, (d, dn) in enumerate(ENC):
        for a, n in (("uncalibrated", "None (threshold 0.5)"), ("stale", "Original policy, reused"), ("policy_joint", "Each version, joint"), ("fact_level", "Fact-level")):
            x = [r for r in F if r["det"] == d and r["where"] == "pool" and r["arm"] == a and r["policy"] in NEW]
            f = sum(any(r["under"] > .05 for r in x if r["seed"] == s) for s in range(5, 15))
            L.append(f"{dn} & {n} & " + " & ".join(f"{100 * np.mean([r[k] for r in x]):.1f}" for k in ("correct", "under", "over")) + f" & {f}/10 \\\\")
        L.append(r"\midrule" if i < 2 else r"\bottomrule")
    write("table_crossborder_calibrated", L + [r"\end{tabular}"])
    arms = [("stale_joint", "Original policy, reused"), ("recert_all_joint_opt+cal", "Listed policies, joint"), ("fact0.05_opt+cal", "Fact-level")]
    L = [r"\begin{tabular}{llrrrrrr}", r"\toprule", r" & & \multicolumn{3}{c}{Held-out groups} & \multicolumn{3}{c}{Source-shift test} \\", r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}", r"Encoder & Margin & Fail. & Under & Over & Fail. & Under & Over \\", r"\midrule"]
    for i, (d, dn) in enumerate(ENC):
        for a, n in arms:
            c = []
            for w, k in (("pool", "same"), ("test", "shift")):
                if d == "e5":
                    s = stat(sets[k], "encoder", a); c += [f"{s['fail']}/10", f"{100 * s['joint']:.1f}", f"{100 * s['over']:.1f}"]
                else:
                    s = json.loads((HERE / f"results/models/{d}_thai_{w}.json").read_text())["summary"][f"thai/{w}/{d}/{a}"]; c += [f"{s['joint_fail']}/10", f"{s['under_all']:.1f}", f"{s['over']:.1f}"]
            L.append(f"{dn} & {n} & " + " & ".join(c) + r" \\")
        L.append(r"\midrule" if i < 2 else r"\bottomrule")
    write("table_policies35", L + [r"\end{tabular}"])


if __name__ == "__main__":
    main()
