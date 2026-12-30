"""Open the held-out test split once, after the method was fixed. Encoder seeds 5-14 (weights kept) and TF-IDF on the same splits."""
import json, sys
from pathlib import Path
from common import HERE, np, one_per_group, pack, policies, read, split, tfidf_scores
from compare import fit_arms, score, summarise
from policyasguard.policy_cert import take

weights, scores = Path(sys.argv[1]), HERE / "results/encoder_scores"
out = HERE / "results/final_test.json"
if out.exists():
    sys.exit("test was already opened; results/final_test.json exists")
from policyasguard.detector import Detector  # noqa: E402
text, group, Y = read("train", "dev")
tt, tg, tY = read("test")
P, R = policies(), []
info = {"rows": len(tt), "templates": len(set(tg)), "templates_shared_with_train_dev": len(set(tg) & set(group)),
        "texts_shared_with_train_dev": len(set(tt) & set(text)), "prevalence": tY.mean(0).round(4).tolist()}
print(info, flush=True)
for seed in range(5, 15):
    fit, opt, cal, _ = split(group, seed)
    oc = np.r_[one_per_group(opt, group, seed), cal]
    te, _ = Detector(weights / f"{seed}.pt").score(tt)
    tf = tfidf_scores(text, Y, fit, tt)
    for det, S, St in (("encoder", np.load(scores / f"{seed}.npz")["scores"], te), ("tfidf", tf[:len(text)], tf[len(text):])):
        D = pack(Y, S)
        R += score(P, fit_arms(P, take(D, opt), take(D, cal), take(D, oc)), pack(tY, St), tg, dict(det=det, seed=seed, cal_n=len(cal)))
    print("seed", seed, flush=True)
res = {"test": info, "summary": summarise(R)}
out.write_text(json.dumps(res, indent=1))
(HERE / "results/final_test_records.json").write_text(json.dumps(R))
for k, v in res["summary"].items():
    print(f"{k:32}", *(f"{a} {b}" for a, b in v.items()))
