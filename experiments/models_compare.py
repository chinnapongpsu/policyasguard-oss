"""Compare calibration strategies for the additional detectors. Same splits, policies and arms as the E5 and TF-IDF detectors."""
import argparse, json
from concurrent.futures import ProcessPoolExecutor
import common, compare
from policyasguard.fact_cert import certify_facts, certify_policy_margin
from policyasguard.lang import decide
from policyasguard.policy_cert import estimate, gold, take
from models_data import CORPUS_FACTS, HERE, corpus, np, one_per_group, split
from policy_tools import ARMS, make_policy, summary

SCORES = HERE / "results/models"


def job(a):
    det, name, seed, where = a
    text, group, Y, ttext, tg, tY = corpus(name, labels=where == "test"); facts = CORPUS_FACTS[name]
    z = np.load(SCORES / f"{det}_{name}/{seed}.npz"); S, St = z["scores"], z["test_scores"]
    fit, opt, cal, ev = split(group, seed); oc = np.r_[one_per_group(opt, group, seed), cal]
    pack = lambda y, s: {"attrs": {k: y[:, i] for i, k in enumerate(facts)}, "scores": {k: s[:, i] for i, k in enumerate(facts)}, "ctx": {}}
    P = common.policies()
    rules = json.loads((HERE / "policies/study_policies.json").read_text())["base"]
    ed = {"base": P["base"], **{f"block_{k}": make_policy(f"block_{k}", {**rules, "e": ("block", k)}, facts) for k in facts if k != "credential"}}
    compare.FACTS = facts
    D = pack(Y, S); OC = take(D, oc); arms = compare.fit_arms(P, take(D, opt), take(D, cal), OC)
    st, fc = certify_policy_margin(P["base"], OC, facts, .05, .05, True), certify_facts(OC, facts, .05, .05)
    arms["stale_joint_opt+cal"] = lambda p: (st.thresholds, st.certified)
    arms = {k: arms[k] for k in ARMS}
    E, g = (take(D, ev), group[ev]) if where == "pool" else (pack(tY, St), tg)
    tag = dict(det=det, seed=seed, set=name, labels=where)
    R = compare.score(P, arms, E, g, tag)
    ER = compare.score(ed, {k: arms[k] for k in ("stale_joint_opt+cal", "fact0.05_opt+cal")}, E, g, tag)
    _, inv, n = np.unique(g, return_inverse=True, return_counts=True); w = 1 / n[inv]; w = w / w.sum()
    base = {k: float(w[decide(P["base"], estimate(P["base"], E, c.thresholds))[1] < gold(P["base"], E)].sum()) for k, c in (("stale", st), ("fact", fc))}
    from sklearn.metrics import roc_auc_score
    auc = [float(roc_auc_score(E["attrs"][k], E["scores"][k])) for k in facts]
    return R, ER, dict(**tag, n=len(oc), fact_margin=fc.margin, fact_ok=fc.certified, stale_margin=st.margin, base_under=base, auc=auc)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("det", choices=["distilmbert", "mmbert"]); ap.add_argument("corpus", choices=list(CORPUS_FACTS)); ap.add_argument("where", choices=["pool", "test"])
    a = ap.parse_args(); f = SCORES / f"{a.det}_{a.corpus}_{a.where}.json"
    if a.where == "test" and f.exists():
        raise SystemExit("already evaluated on this test set")
    with ProcessPoolExecutor(5) as ex:
        res = list(ex.map(job, [(a.det, a.corpus, s, a.where) for s in range(5, 15)]))
    R, E, M = [r for x in res for r in x[0]], [r for x in res for r in x[1]], [x[2] for x in res]
    o = {"summary": summary(R), "edits": summary(E), "runs": M}
    f.write_text(json.dumps(o)); (SCORES / f"{a.det}_{a.corpus}_{a.where}_records.json").write_text(json.dumps({"policies": R, "edits": E}))
    for p in ("summary", "edits"):
        for k, v in o[p].items():
            print(p[:4], f"{k:44}", *(f"{x} {y}" for x, y in v.items()))
    print("base over 5%:", {k: sum(m["base_under"][k] > .05 for m in M) for k in ("stale", "fact")}, "fact certified", sum(m["fact_ok"] for m in M), "margins", [m["fact_margin"] for m in M])
    print("mean AUC", dict(zip(CORPUS_FACTS[a.corpus], np.mean([m["auc"] for m in M], 0).round(3))))
