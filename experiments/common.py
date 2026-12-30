"""Shared data, policies, detectors and splits (same splits as round 1: seed 5000+s)."""
import json, os, re, sys
from pathlib import Path
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(k, "1")
import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from policyasguard.lang import load  # noqa: E402

SPANS = {"name": ["name"], "contact": ["phone", "email"], "address": ["address"], "gov_id": ["national_id", "passport"],
         "financial": ["bank_account", "card_number"], "credential": ["credential"], "health": ["health"],
         "special": ["special_category"], "other_id": ["other_identifier", "dob"]}
FACTS = list(SPANS)


def read(*splits):
    rows = []
    for s in splits:
        for line in (HERE / f"data/{s}.jsonl").open(encoding="utf-8"):
            r = json.loads(line)
            t = r["state"] if isinstance(r["state"], str) else json.dumps(r["state"], ensure_ascii=False)
            kinds = {p["type"] for p in r["meta"]["pii_spans"]}
            rows.append((t, r["meta"]["template_id"] or r["id"], [bool(kinds & set(SPANS[a])) for a in FACTS]))
    t, g, y = zip(*rows)
    return list(t), np.array(g), np.array(y)


def policies():
    """The 35 edited policies of round 1 plus the base policy, unchanged."""
    rules = json.loads((HERE / "policies/study_policies.json").read_text())
    src = lambda n, rs: "\n".join([f"policy {n}", *(f"fact {a} : detected" for a in FACTS), "default allow",
                                   *(f"rule {k} : {act} when {c}" for k, (act, c) in rs.items())])
    return {n: load([src(n, r)])[n] for n, r in rules.items()}


def split(group, seed):
    r = np.random.default_rng(5000 + seed)
    gs = r.permutation(np.unique(group))
    n = int(.35 * len(gs))
    g2 = gs[n:]
    c, d = int(.23 * len(g2)), int(.54 * len(g2))
    fit, opt, cal, ev = (np.flatnonzero(np.isin(group, g)) for g in (gs[:n], g2[:c], g2[c:d], g2[d:]))
    single = np.array([r.choice(cal[group[cal] == g]) for g in np.unique(group[cal])])
    return fit, opt, single, ev


def tfidf_scores(text, Y, fit, extra=()):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    z = np.array([re.sub(r"[0-9๐-๙]", "0", t) for t in [*text, *extra]], dtype=object)
    vec = TfidfVectorizer(analyzer="char", ngram_range=(1, 4), min_df=2, sublinear_tf=True, max_features=150_000)
    X = vec.fit_transform(z[fit])
    A = vec.transform(z)
    return np.stack([LogisticRegression(alpha=1 / 30, class_weight="balanced", max_iter=1000).fit(X, Y[fit, i]).predict_proba(A)[:, 1]
                     for i in range(len(FACTS))], 1)


def pack(Y, S):
    return {"attrs": {a: Y[:, i] for i, a in enumerate(FACTS)}, "scores": {a: S[:, i] for i, a in enumerate(FACTS)}, "ctx": {}}


def one_per_group(idx, group, seed):
    r = np.random.default_rng(9000 + seed)
    return np.array([r.choice(idx[group[idx] == g]) for g in np.unique(group[idx])])
