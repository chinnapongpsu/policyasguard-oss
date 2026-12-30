"""One model decides the action, or one model labels facts and rules decide. The border policy then changes.
Both arms use the same frozen encoder vectors, rows, classifier family and tuning rule. They differ only in what the classifier predicts."""
import argparse, json, os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(v, "1")
from concurrent.futures import ProcessPoolExecutor
import warnings
import common, nemo_data, policy_tools
from common import FACTS, HERE, np, one_per_group
from policyasguard.fact_cert import MARGINS, certify_facts
from policyasguard.lang import decide
from policyasguard.policy_cert import binom_cdf, estimate, gold, take

OUT = HERE / "results/direct"
ENC = ["e5", "distilmbert", "mmbert"]
REG = [1e-3, 1e-2, 1e-1, 1.]             # penalty strengths; each classifier picks one on the optimisation split
BASE = "v0_sensitive_local"
HALF = {f: (.5, .5) for f in FACTS}


def versions():
    R = json.loads((HERE / "policies/crossborder_policies.json").read_text())
    return {n: policy_tools.make_policy(n, r, FACTS) for n, r in R.items()}


def fit_head(X, y, Xo, yo, classes):
    """Class probabilities as a function. Penalty chosen by log loss on the optimisation split."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(X); A, B = sc.transform(X), sc.transform(Xo); best = None
    for a in REG:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore"); m = LogisticRegression(alpha=a * len(y), max_iter=300).fit(A, y)
        def prob(Z, m=m):
            P = np.zeros((len(Z), classes)); P[:, m.classes_.astype(int)] = m.predict_proba(Z); return P
        ll = -np.log(np.clip(prob(B)[np.arange(len(yo)), yo], 1e-12, 1)).mean()
        if best is None or ll < best[0]:
            best = (ll, prob)
    return lambda Z: best[1](sc.transform(Z))


def strict(P, m):
    """Strictest action whose probability of being needed is at least sigmoid(-m)."""
    tail = np.cumsum(P[:, ::-1], 1)[:, ::-1]
    return np.where(tail >= 1 / (1 + np.exp(m)), np.arange(P.shape[1]), 0).max(1)


def calibrate_direct(P, g, alpha=.05, delta=.05):
    """The same margin path and exact binomial test as fact-level calibration, applied to the action classifier."""
    best = None
    for m in MARGINS:
        if binom_cdf(int((strict(P, m) < g).sum()), len(g), alpha) > delta:
            break
        best = float(m)
    return best


def job(a):
    det, name, seed, where = a
    if name == "thai":
        text, group, Y = common.read("train", "dev"); _, tg, tY = common.read("test"); fit, opt, cal, ev = common.split(group, seed)
    else:
        text, group, Y, _, tg, tY = nemo_data.corpus(test_labels=where == "test"); fit, opt, cal, ev = nemo_data.split(group, seed)
    X = np.load(OUT / f"embeddings/{det}_{name}.npy"); X, Xt = X[:len(text)], X[len(text):]
    oc = np.r_[one_per_group(opt, group, seed), cal]
    Xe, Ye, g = (X[ev], Y[ev], group[ev]) if where == "pool" else (Xt, tY, tg)
    V = versions(); D, E = common.pack(Y, Y.astype(float)), common.pack(Ye, Ye.astype(float))
    G, GE = {n: np.asarray(gold(p, D)) for n, p in V.items()}, {n: np.asarray(gold(p, E)) for n, p in V.items()}
    direct = {n: fit_head(X[fit], G[n][fit], X[opt], G[n][opt], 4) for n in V}
    heads = [fit_head(X[fit], Y[fit, i].astype(int), X[opt], Y[opt, i].astype(int), 2) for i in range(len(FACTS))]
    fs = lambda Z: np.stack([h(Z)[:, 1] for h in heads], 1)
    fact_oc, fact_e = common.pack(Y[oc], fs(X[oc])), common.pack(Ye, fs(Xe))
    cert = certify_facts(fact_oc, FACTS, .05, .05); PE = {n: h(Xe) for n, h in direct.items()}
    m0 = calibrate_direct(direct[BASE](X[oc]), G[BASE][oc]); full = np.full(len(Xe), 3)
    _, inv, size = np.unique(g, return_inverse=True, return_counts=True); w = 1 / size[inv]; w = w / w.sum(); R = []
    for n, p in V.items():
        mn = m0 if n == BASE else calibrate_direct(direct[n](X[oc]), G[n][oc])
        A = {"direct_keep": PE[BASE].argmax(1), "direct_refit": PE[n].argmax(1), "facts_rules": decide(p, estimate(p, fact_e, HALF))[1],
             "direct_keep_cal": full if m0 is None else strict(PE[BASE], m0), "direct_refit_cal": full if mn is None else strict(PE[n], mn),
             "facts_rules_cal": decide(p, estimate(p, fact_e, cert.thresholds))[1]}
        t, ch = GE[n], GE[n] != GE[BASE]
        for arm, h in A.items():
            h = np.asarray(h) + np.zeros(len(t), int)
            R.append(dict(det=det, set=name, where=where, seed=seed, policy=n, arm=arm, correct=float(w[h == t].sum()), under=float(w[h < t].sum()), over=float(w[h > t].sum()),
                          changed=float(w[ch].sum()), changed_correct=float(w[ch & (h == t)].sum())))
    return R, dict(det=det, set=name, where=where, seed=seed, direct_margin=m0, fact_margin=cert.margin if cert.certified else None, fit_rows=len(fit))


def table(R):
    T = {}
    for k in dict.fromkeys((r["set"], r["where"], r["det"], r["policy"], r["arm"]) for r in R):
        x = [r for r in R if (r["set"], r["where"], r["det"], r["policy"], r["arm"]) == k]; mean = lambda f: round(100 * float(np.mean([r[f] for r in x])), 1); c = sum(r["changed"] for r in x)
        T["/".join(k)] = dict(correct=mean("correct"), under=mean("under"), over=mean("over"), changed_correct=round(100 * sum(r["changed_correct"] for r in x) / c, 1) if c else None, fail=sum(r["under"] > .05 for r in x))
    return T


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("corpus", choices=["thai", "nemotron"]); ap.add_argument("where", choices=["pool", "test"]); a = ap.parse_args()
    f = OUT / f"{a.corpus}_{a.where}.json"
    if a.where == "test" and f.exists():
        raise SystemExit("already evaluated on this test set")
    with ProcessPoolExecutor(6) as ex:
        res = list(ex.map(job, [(d, a.corpus, s, a.where) for d in ENC for s in range(5, 15)]))
    R, M = [r for x in res for r in x[0]], [x[1] for x in res]
    f.write_text(json.dumps({"summary": table(R), "records": R, "runs": M}))
    for k, v in table(R).items():
        print(f"{k:62}", *(f"{x} {y}" for x, y in v.items()))
