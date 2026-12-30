"""Before and after fine-tuning: the frozen-encoder experiment repeated with fine-tuned encoders on identical splits and evaluation rows."""
import argparse, json, os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import direct_compare as dc
import common
from common import FACTS, HERE, np, one_per_group
from ft_data import SEEDS, load
from policyasguard.fact_cert import certify_facts
from policyasguard.lang import decide
from policyasguard.policy_cert import estimate, gold

FT, EMB, OUT = Path(os.environ.get("FT_DIR", HERE / "results/ft")), HERE / "results/ft/embeddings", HERE / "results/ft"
V0, V5 = dc.BASE, "v5_safeguards_signed"
REFIT = {"e5"}                                       # fine-tuned refits were run for E5 only


def near_duplicates(train, rows, cut=.8):
    """Rows whose closest training text has character 5-gram cosine above `cut`, digits masked."""
    import re
    from sklearn.feature_extraction.text import HashingVectorizer
    n = lambda t: re.sub(r"\s+", " ", re.sub(r"[0-9๐-๙]", "0", t.lower())).strip()
    v = HashingVectorizer(analyzer="char", ngram_range=(5, 5), n_features=2**20, alternate_sign=False)
    return (v.transform([n(t) for t in rows]) @ v.transform([n(t) for t in train]).T).max(1).toarray().ravel() > cut


def frozen(det, corpus, Y, G, fit, opt, n):
    X = np.load(EMB / f"{det}_{corpus}.npy")
    act = {v: dc.fit_head(X[:n][fit], G[v][fit], X[:n][opt], G[v][opt], 4)(X) for v in G}
    F = np.stack([dc.fit_head(X[:n][fit], Y[fit, i].astype(int), X[:n][opt], Y[opt, i].astype(int), 2)(X)[:, 1] for i in range(len(FACTS))], 1)
    return act, F


def tuned(det, corpus, seed):
    get = lambda t: np.concatenate([(z := np.load(FT / f"{det}_{corpus}_{t}/{seed}.npz"))["scores"], z["test_scores"]])
    act = {V0: get(V0)}
    if det in REFIT:
        act |= {v: get(v) for v in dc.versions() if v not in (V0, V5)}
        act[V5] = act[V0][:, [0, 2, 1, 3]]           # v5 renames the local class of v0 to alert, so no new fit is needed
    return act, get("facts")


def job(a):
    det, corpus, seed, where = a
    text, group, Y, tt, tg, tY, split = load(corpus, test_labels=where == "test"); fit, opt, cal, ev = split(group, seed); n = len(text)
    oc = np.r_[one_per_group(opt, group, seed), cal]; V = dc.versions(); D = common.pack(Y, Y.astype(float)); G = {v: np.asarray(gold(p, D)) for v, p in V.items()}
    ix, Ye, g, rows = (ev, Y[ev], group[ev], [text[i] for i in ev]) if where == "pool" else (np.arange(n, n + len(tt)), tY, tg, tt)
    E = common.pack(Ye, Ye.astype(float)); GE = {v: np.asarray(gold(p, E)) for v, p in V.items()}; dup = near_duplicates([text[i] for i in fit], rows); R = []
    for stage, (act, F) in (("frozen", frozen(det, corpus, Y, G, fit, opt, n)), ("tuned", tuned(det, corpus, seed))):
        assert np.isfinite(F[np.r_[oc, ix]]).all()
        cert, fe = certify_facts(common.pack(Y[oc], F[oc]), FACTS, .05, .05), common.pack(Ye, F[ix]); m0 = dc.calibrate_direct(act[V0][oc], G[V0][oc]); full = np.full(len(ix), 3)
        for v, p in V.items():
            A = {"direct_keep": act[V0][ix].argmax(1), "facts_rules": decide(p, estimate(p, fe, dc.HALF))[1],
                 "direct_keep_cal": full if m0 is None else dc.strict(act[V0][ix], m0), "facts_rules_cal": decide(p, estimate(p, fe, cert.thresholds))[1]}
            if v in act:
                mv = m0 if v == V0 else dc.calibrate_direct(act[v][oc], G[v][oc])
                A |= {"direct_refit": act[v][ix].argmax(1), "direct_refit_cal": full if mv is None else dc.strict(act[v][ix], mv)}
            for sub, keep in (("all", np.ones(len(ix), bool)), ("no_near_duplicates", ~dup)):
                _, inv, size = np.unique(g[keep], return_inverse=True, return_counts=True); w = 1 / size[inv]; w = w / w.sum(); t = GE[v][keep]; ch = t != GE[V0][keep]
                for arm, h in A.items():
                    h = (np.asarray(h) + np.zeros(len(ix), int))[keep]
                    R.append(dict(stage=stage, rows=sub, det=det, set=corpus, where=where, seed=seed, policy=v, arm=arm, correct=float(w[h == t].sum()), under=float(w[h < t].sum()), over=float(w[h > t].sum()),
                                  changed=float(w[ch].sum()), changed_correct=float(w[ch & (h == t)].sum())))
    return R


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("where", choices=["pool", "test"]); a = ap.parse_args(); f = OUT / f"{a.where}.json"
    if a.where == "test" and f.exists():
        raise SystemExit("already evaluated on the test sets")
    with ProcessPoolExecutor(6) as ex:
        R = [r for x in ex.map(job, [(d, c, s, a.where) for c in ("thai", "nemotron") for d in ("e5", "distilmbert", "mmbert") for s in SEEDS]) for r in x]
    f.write_text(json.dumps(R)); print(len(R), "records")
