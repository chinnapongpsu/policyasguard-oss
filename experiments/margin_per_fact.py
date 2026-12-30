"""Added after review of the draft. Uses stored fact scores only; no model is trained.
1. One threshold pair per fact. The optimisation groups fix the shape: for each fact, the largest logit distance from zero among its wrong labels, for missed
   and for false facts, with a floor of 0.5. A common factor t from 3 to 0 (49 steps) scales the shape. The calibration groups (not used for the shape) test
   P(W) <= alpha along this path in fixed order, so the bound holds as for the common margin. The design was fixed before any evaluation row was scored.
2. The runtime rule for truncated texts: a false label becomes unknown.
Usage: margin_per_fact.py"""
import itertools, json
from concurrent.futures import ProcessPoolExecutor
import common, direct_compare as dc
from common import FACTS, HERE, np, one_per_group
from ft_data import SEEDS, load
from policyasguard.fact_cert import certify_facts, wrong
from policyasguard.lang import decide
from policyasguard.policy_cert import binom_cdf, estimate, gold

FLOOR, PATH = .5, np.linspace(3, 0, 49)
sig = lambda z: 1 / (1 + np.exp(-z)); logit = lambda p: np.log(np.clip(p, 1e-9, 1 - 1e-9) / np.clip(1 - p, 1e-9, 1 - 1e-9))


def per_fact(So, Yo, Sc, Yc, alpha=.05, delta=.05):
    z = logit(So); lo = np.maximum(np.where(Yo, -z, -np.inf).max(0), FLOOR); hi = np.maximum(np.where(~Yo, z, -np.inf).max(0), FLOOR)
    C = common.pack(Yc, Sc); best = {a: (-np.inf, np.inf) for a in FACTS}; t0 = None
    for t in PATH:
        th = {a: (sig(-t * lo[i]), sig(t * hi[i])) for i, a in enumerate(FACTS)}
        if binom_cdf(int(wrong(C, th).sum()), len(Yc), alpha) > delta:
            break
        best, t0 = th, float(t)
    return best, t0


def scaled(So, Yo, Sc, Yc, alpha=.05, delta=.05):
    """Second shape, set after the first one often failed its first test: the path of the article (12 to 0), multiplied for each fact and type of error by
    a factor between 0.5 and 1 in proportion to the same optimisation distances."""
    z = logit(So); lo = np.maximum(np.where(Yo, -z, 0).max(0), 0); hi = np.maximum(np.where(~Yo, z, 0).max(0), 0); top = max(lo.max(), hi.max(), 1e-9)
    lo, hi = np.maximum(lo / top, .5), np.maximum(hi / top, .5); C = common.pack(Yc, Sc); best = {a: (-np.inf, np.inf) for a in FACTS}; t0 = None
    for t in np.arange(12, -.01, -.25):
        th = {a: (sig(-t * lo[i]), sig(t * hi[i])) for i, a in enumerate(FACTS)}
        if binom_cdf(int(wrong(C, th).sum()), len(Yc), alpha) > delta:
            break
        best, t0 = th, float(t)
    return best, t0


def rates(P, th, Y, S, g, cut=None):
    E = common.pack(Y, S); _, inv, n = np.unique(g, return_inverse=True, return_counts=True); w = 1 / n[inv]; w = w / w.sum(); R = []
    for v, p in P.items():
        e = estimate(p, E, th)
        if cut is not None:
            e = {**e, **{a: np.where(cut & (np.asarray(e[a]) == 0), 1, e[a]) for a in FACTS if a in e}}
        h, t = decide(p, e)[1], gold(p, E); R.append(dict(policy=v, correct=float(w[h == t].sum()), under=float(w[h < t].sum()), over=float(w[h > t].sum())))
    return R


def job(a):
    kind, det, corpus, seed = a; R = []
    if kind == "main":                                    # main experiment, reserved test sets
        t, g, Y, tt, tg, tY, split = load(corpus, test_labels=True); z = np.load(HERE / f"results/ft/{det}_{corpus}_facts/{seed}.npz"); V = dc.versions()
        fit, opt, cal, ev = split(g, seed); sets = [("border/test", V, tY, z["test_scores"], tg)]; S = z["scores"]
        o = one_per_group(opt, g, seed)                   # only one row per optimisation group was scored
    else:                                                 # calibration study, Thai corpus
        t, g, Y = common.read("train", "dev"); tt, tg, tY = common.read("test"); V = dc.versions(); P35 = {k: p for k, p in common.policies().items() if k != "base"}
        z = np.load(HERE / (f"results/encoder_scores/{seed}.npz" if det == "e5" else f"results/models/{det}_thai/{seed}.npz")); S = z["scores"]
        fit, opt, cal, ev = common.split(g, seed); o = one_per_group(opt, g, seed); sets = [("border/heldout", V, Y[ev], S[ev], g[ev]), ("35/heldout", P35, Y[ev], S[ev], g[ev])]
        if "test_scores" in z.files:
            sets.append(("35/shift", P35, tY, z["test_scores"], tg))
    oc = np.r_[o, cal]; assert np.isfinite(S[oc]).all()
    pf, t1 = per_fact(S[o], Y[o], S[cal], Y[cal]); ps, t2 = scaled(S[o], Y[o], S[cal], Y[cal]); T = {"per_fact": t1, "scaled": t2}; arms = {"none": dc.HALF, "common": certify_facts(common.pack(Y[oc], S[oc]), FACTS, .05, .05).thresholds, "common_cal": certify_facts(common.pack(Y[cal], S[cal]), FACTS, .05, .05).thresholds, "per_fact": pf, "scaled": ps}
    for name, P, y, s, gg in sets:
        assert np.isfinite(s).all()
        for arm, th in arms.items():
            R += [dict(study=kind, det=det, corpus=corpus, seed=seed, set=name, arm=arm, t=T.get(arm), **r) for r in rates(P, th, y, s, gg)]
        if kind == "main":
            cut = np.load(HERE / f"results/ft/truncated_{det}_{corpus}.npy")
            for arm in ("none", "common"):
                R += [dict(study=kind, det=det, corpus=corpus, seed=seed, set=name, arm=arm + "_cut", cut=float(cut.mean()), **r) for r in rates(P, arms[arm], y, s, gg, cut)]
    return R


def lengths():
    from transformers import AutoTokenizer
    from direct_embed import MODELS
    for c in ("thai", "nemotron"):
        tt = load(c)[3]
        for m, (name, rev) in MODELS.items():
            f = HERE / f"results/ft/truncated_{m}_{c}.npy"
            if not f.exists():
                np.save(f, np.array([len(x) > 512 for x in AutoTokenizer.from_pretrained(name, revision=rev)(list(tt), verbose=False)["input_ids"]]))


if __name__ == "__main__":
    lengths(); D = ("e5", "distilmbert", "mmbert"); f = HERE / "results/ft/margin_per_fact.json"
    if not f.exists():
        J = [("main", d, c, s) for d in D for c in ("thai", "nemotron") for s in SEEDS] + [("calibration", d, "thai", s) for d in D for s in range(5, 15)]
        with ProcessPoolExecutor(6) as ex:
            f.write_text(json.dumps([r for x in ex.map(job, J) for r in x]))
    R = json.loads(f.read_text())
    for k in dict.fromkeys((r["study"], r["corpus"], r["set"], r["det"], r["arm"]) for r in R):
        x = [r for r in R if (r["study"], r["corpus"], r["set"], r["det"], r["arm"]) == k and not r["policy"].startswith("v0")]; S = sorted({r["seed"] for r in x}); m = lambda q: 100 * np.mean([r[q] for r in x])
        print(f"{k[1]:9}{k[2]:15}{k[3]:12}{k[4]:11} correct {m('correct'):5.1f} under {m('under'):4.1f} over {m('over'):4.1f} fail {sum(any(r['under'] > .05 for r in x if r['seed'] == s) for s in S)}/{len(S)}", "" if "cut" not in x[0] else f"cut {100*x[0]['cut']:.1f}%")
