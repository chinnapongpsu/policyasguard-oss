"""Policies from rule dictionaries, and a summary of calibration records."""
from common import load, np

ARMS = ["fixed", "per_label", "stale_joint", "stale_joint_opt+cal", "recert_joint", "recert_all_joint_opt+cal", "fact0.05_opt+cal"]


def make_policy(name, rules, facts):
    return load(["\n".join([f"policy {name}", *(f"fact {a} : detected" for a in facts), "default allow",
                            *(f"rule {k} : {act} when {c}" for k, (act, c) in rules.items())])])[name]


def summary(R):
    out = {}
    for key in dict.fromkeys((r["set"], r["labels"], r["det"], r["arm"]) for r in R):
        x = [r for r in R if (r["set"], r["labels"], r["det"], r["arm"]) == key]
        seeds = sorted({r["seed"] for r in x}); m = lambda f: round(100 * float(np.mean([r[f] for r in x])), 2)
        out["/".join(key)] = dict(splits=len(seeds), joint_fail=sum(any(r["joint"] > .05 for r in x if r["seed"] == s) for s in seeds),
                                  under_all=m("joint"), under_protected=m("cond"), over=m("over"), W=m("W"),
                                  W_fail=sum(next(r["W"] for r in x if r["seed"] == s) > .05 for s in seeds))
    return out
