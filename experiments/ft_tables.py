"""Write the before/after training tables. Usage: ft_tables.py <output folder> [folder with pool.json and test.json]. Cells without a record show `--`."""
import json, sys
from pathlib import Path
from common import HERE, np
from direct_tables import ENC, NAMES, NEW, V0
OUT, SRC = Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / "results/ft"
COR, STAGE = [("thai", "Thai"), ("nemotron", "Nemotron")], [("frozen", "Before"), ("tuned", "After")]
ARMS = ["direct_keep", "facts_rules", "direct_refit"]


def index(where):
    f, T = SRC / f"{where}.json", {}
    for r in json.loads(f.read_text()) if f.exists() else []:
        T.setdefault((r["set"], r["det"], r["stage"], r["rows"], r["arm"]), []).append(r)
    return T


def val(R, field, policies):
    """Mean over runs and policies, in percent. All policies must be present, so a partial refit never looks complete."""
    x = [r[field] for r in R if r["policy"] in policies]
    return 100 * float(np.mean(x)) if x and {r["policy"] for r in R} >= set(policies) else None


show = lambda x: "--" if x is None else f"{x + 0.:.1f}".replace("-0.0", "0.0").replace("-", "$-$")


def write(name, head, body):
    L = [rf"\begin{{tabular}}{{{head[0]}}}", r"\toprule", *head[1:], r"\midrule", *body, r"\bottomrule", r"\end{tabular}"]
    OUT.mkdir(parents=True, exist_ok=True); (OUT / f"{name}.tex").write_text("\n".join(L) + "\n"); print(f"\n{name}", *L, sep="\n")


def blocks(row):
    """One row per corpus, encoder and stage, with a rule between corpora."""
    B = []
    for c, cn in COR:
        B += [r"\midrule"] if B else []
        B += [" & ".join([cn, dn, sn, *row(c, d, s)]) + r" \\" for d, dn in ENC for s, sn in STAGE]
    return B


def main():
    P, T = index("pool"), index("test")
    for name, D, rows in (("table_training", T, "all"), ("table_training_heldout", P, "all"), ("table_training_dedup", T, "no_near_duplicates")):
        def row(c, d, s):
            g = lambda a, p: val(D.get((c, d, s, rows, a), []), "correct", p)
            old, new = [g(a, [V0]) for a in ARMS[:2]], [g(a, NEW) for a in ARMS]
            return map(show, old + new + [None if a is None or b is None else a - b for a, b in zip(old, new)])
        write(name, ["lllrrrrrrr", r" & & & \multicolumn{2}{c}{Original policy} & \multicolumn{3}{c}{After a change} & \multicolumn{2}{c}{Drift} \\", r"\cmidrule(lr){4-5}\cmidrule(lr){6-8}\cmidrule(lr){9-10}",
                     r"Corpus & Encoder & Training & Direct & Facts & Direct & Facts & Refit & Direct & Facts \\"], blocks(row))
    write("table_training_errors", ["lllrrrrrr", r" & & & \multicolumn{3}{c}{Under-enforced} & \multicolumn{3}{c}{Over-restricted} \\", r"\cmidrule(lr){4-6}\cmidrule(lr){7-9}",
          r"Corpus & Encoder & Training & Direct & Facts & Refit & Direct & Facts & Refit \\"],
          blocks(lambda c, d, s: [show(val(T.get((c, d, s, "all", a), []), f, NEW)) for f in ("under", "over") for a in ARMS]))
    write("table_training_versions", ["lrrrrrr", r" & \multicolumn{3}{c}{Thai} & \multicolumn{3}{c}{Nemotron} \\", r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}", r"Policy version & Direct & Facts & Refit & Direct & Facts & Refit \\"],
          [" & ".join([n, *(show(val(T.get((c, "e5", "tuned", "all", a), []), "correct", [v])) for c, _ in COR for a in ARMS)]) + r" \\" for v, n in NAMES.items()])

    def cal(c, d, s):
        o = []
        for a in ("direct_keep_cal", "facts_rules_cal"):
            R = [r for r in T.get((c, d, s, "all", a), []) if r["policy"] in NEW]; seeds = {r["seed"] for r in R}
            o += [show(val(R, f, NEW)) for f in ("correct", "under", "over")] + [f"{sum(any(r['under'] > .05 for r in R if r['seed'] == k) for k in seeds)}/{len(seeds)}" if R else "--"]
        return o
    write("table_training_calibrated", ["lllrrrrrrrr", r" & & & \multicolumn{4}{c}{Direct, calibrated for v0} & \multicolumn{4}{c}{Facts, fact-level margin} \\", r"\cmidrule(lr){4-7}\cmidrule(lr){8-11}",
          r"Corpus & Encoder & Training & Correct & Under & Over & Fail. & Correct & Under & Over & Fail. \\"], blocks(cal))


if __name__ == "__main__":
    main()
