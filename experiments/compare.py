"""Round 2: certify facts once vs certify each policy. One calibration row per template.

Leak is reported two ways: share of all requests (joint) and share of requests needing protection (cond).
Arms: fixed, per_label          no guarantee
      stale_*                  base policy's certificate reused for every edited policy
      recert_*                 each edited policy certified separately, same margin path as fact*
      recert_all_*             recert with delta / number of policies, so all hold at once (as fact* does)
      old_recert_*             round 1 method: thresholds allocated per fact on opt, then certified
      factX                    one fact certificate P(W) <= X, reused for every policy
      factX_opt+cal            same, also using the opt templates, which the margin path does not need
"""
import argparse, json, os
from concurrent.futures import ProcessPoolExecutor
from common import FACTS, HERE, np, one_per_group, pack, policies, read, split, tfidf_scores
from policyasguard.fact_cert import certify_facts, certify_policy_margin, wrong
from policyasguard.lang import decide
from policyasguard.policy_cert import certify, estimate, gold, take, thresholds

ALPHA = DELTA = .05


def fit_arms(P, O, C, OC):
    """Thresholds for each arm: name -> function(policy) -> (thresholds, certified or None)."""
    e = ALPHA / len(FACTS)
    fixed = {a: (.5, .5) for a in FACTS}
    pa = thresholds(P["base"], {(a, s): e for a in FACTS for s in "+-"}, C)
    once = lambda c: lambda p: (c.thresholds, c.certified)

    def each(f):
        def g(p):
            c = f(p)
            return c.thresholds, c.certified
        return g
    arms = {"fixed": lambda p: (fixed, None), "per_label": lambda p: (pa, None)}
    for t, joint in (("joint", True), ("cond", False)):
        arms[f"stale_{t}"] = once(certify_policy_margin(P["base"], C, FACTS, ALPHA, DELTA, joint))
        arms[f"recert_{t}"] = each(lambda p, j=joint: certify_policy_margin(p, C, FACTS, ALPHA, DELTA, j))
        arms[f"recert_all_{t}"] = each(lambda p, j=joint: certify_policy_margin(p, C, FACTS, ALPHA, DELTA / (len(P) - 1), j))
        arms[f"recert_all_{t}_opt+cal"] = each(lambda p, j=joint: certify_policy_margin(p, OC, FACTS, ALPHA, DELTA / (len(P) - 1), j))
        arms[f"old_recert_{t}"] = each(lambda p, j=joint: certify(p, O, C, ALPHA, DELTA, joint=j))
    for x in (.05, .025):
        arms[f"fact{x}"] = once(certify_facts(C, FACTS, x, DELTA))
        arms[f"fact{x}_opt+cal"] = once(certify_facts(OC, FACTS, x, DELTA))
    return arms


def score(P, arms, E, group, tag):
    _, inv, size = np.unique(group, return_inverse=True, return_counts=True)
    w = 1 / size[inv]
    w = w / w.sum()
    out = []
    for n, p in P.items():
        if n == "base":
            continue
        g = gold(p, E)
        for arm, f in arms.items():
            th, ok = f(p)
            hi = decide(p, estimate(p, E, th))[1]
            W = wrong(E, th)
            assert not ((hi < g) & ~W).any()          # the theorem, checked on every row
            leak = float(w[hi < g].sum())
            out.append(dict(**tag, policy=n, arm=arm, ok=ok, prev=float(w[g > 0].sum()), joint=leak, cond=leak / float(w[g > 0].sum()),
                            W=float(w[W].sum()), over=float(w[hi > g].sum())))
    return out


def one(job):
    det, seed, scores_dir = job
    text, group, Y = read("train", "dev")
    fit, opt, cal, ev = split(group, seed)
    S = tfidf_scores(text, Y, fit) if det == "tfidf" else np.load(f"{scores_dir}/{seed}.npz")["scores"]
    D, P = pack(Y, S), policies()
    return score(P, fit_arms(P, take(D, opt), take(D, cal), take(D, np.r_[one_per_group(opt, group, seed), cal])), take(D, ev), group[ev], dict(det=det, seed=seed, cal_n=len(cal)))


def summarise(R):
    out = {}
    for d in sorted({r["det"] for r in R}):
        for arm in dict.fromkeys(r["arm"] for r in R):
            x = [r for r in R if r["det"] == d and r["arm"] == arm]
            m = lambda f: round(float(np.mean([f(r) for r in x])), 4)
            seeds = sorted({r["seed"] for r in x})
            # "any policy over" is the event the fact certificate controls: at most delta of the splits
            out[f"{d}/{arm}"] = dict(splits=len(seeds), certified=m(lambda r: bool(r["ok"])) if x[0]["ok"] is not None else None,
                                     joint_over=m(lambda r: r["joint"] > ALPHA), cond_over=m(lambda r: r["cond"] > ALPHA),
                                     any_policy_cond_over=round(float(np.mean([any(r["cond"] > ALPHA for r in x if r["seed"] == s) for s in seeds])), 4),
                                     any_policy_joint_over=round(float(np.mean([any(r["joint"] > ALPHA for r in x if r["seed"] == s) for s in seeds])), 4),
                                     joint=m(lambda r: r["joint"]), cond=m(lambda r: r["cond"]), W=m(lambda r: r["W"]), over=m(lambda r: r["over"]))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tfidf-seeds", type=int, default=40)
    ap.add_argument("--encoder-scores", default=str(HERE / "results/encoder_scores"))
    ap.add_argument("--out", default=str(HERE / "results/round2.json"))
    a = ap.parse_args()
    es = sorted(int(f[:-4]) for f in os.listdir(a.encoder_scores) if f.endswith(".npz")) if os.path.isdir(a.encoder_scores) else []
    jobs = [("encoder", s, a.encoder_scores) for s in es] + [("tfidf", s, None) for s in range(a.tfidf_seeds)]
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) // 2)) as ex:
        R = [r for rs in ex.map(one, jobs) for r in rs]
    out = {"alpha": ALPHA, "delta": DELTA, "encoder_seeds": es, "summary": summarise(R)}
    json.dump(out, open(a.out, "w"), indent=1)
    json.dump(R, open(a.out.replace(".json", "_records.json"), "w"))
    for k, v in out["summary"].items():
        print(f"{k:28}", *(f"{a} {b}" for a, b in v.items()))
