"""Border policy versions with the existing fine-tuned fact detectors on the Thai corpus: what calibration adds to facts plus rules."""
import json
from concurrent.futures import ProcessPoolExecutor
import common
from common import FACTS, HERE, np, one_per_group
from direct_compare import BASE, HALF, OUT, versions
from policyasguard.fact_cert import certify_facts, certify_policy_margin
from policyasguard.lang import decide
from policyasguard.policy_cert import estimate, gold, take


def job(a):
    det, seed = a
    text, group, Y = common.read("train", "dev"); _, tg, tY = common.read("test"); fit, opt, cal, ev = common.split(group, seed)
    z = np.load(HERE / (f"results/encoder_scores/{seed}.npz" if det == "e5" else f"results/models/{det}_thai/{seed}.npz"))
    D = common.pack(Y, z["scores"]); OC = take(D, np.r_[one_per_group(opt, group, seed), cal]); V = versions()
    st, fc = certify_policy_margin(V[BASE], OC, FACTS, .05, .05, True), certify_facts(OC, FACTS, .05, .05)
    sets = {"pool": (take(D, ev), group[ev])}
    if "test_scores" in z.files:                 # E5 test scores were not archived
        sets["test"] = (common.pack(tY, z["test_scores"]), tg)
    R = []
    for where, (E, g) in sets.items():
        _, inv, n = np.unique(g, return_inverse=True, return_counts=True); w = 1 / n[inv]; w = w / w.sum(); g0 = gold(V[BASE], E)
        for v, p in V.items():
            t = gold(p, E); ch = t != g0; pj = certify_policy_margin(p, OC, FACTS, .05, .05 / len(V), True)
            for arm, th in (("uncalibrated", HALF), ("stale", st.thresholds), ("policy_joint", pj.thresholds), ("fact_level", fc.thresholds)):
                h = decide(p, estimate(p, E, th))[1]
                R.append(dict(det=det, where=where, seed=seed, policy=v, arm=arm, correct=float(w[h == t].sum()), under=float(w[h < t].sum()), over=float(w[h > t].sum()), changed=float(w[ch].sum()), changed_correct=float(w[ch & (h == t)].sum())))
    return R


if __name__ == "__main__":
    with ProcessPoolExecutor(6) as ex:
        R = [r for x in ex.map(job, [(d, s) for d in ("e5", "distilmbert", "mmbert") for s in range(5, 15)]) for r in x]
    (OUT / "finetuned_thai.json").write_text(json.dumps(R))
