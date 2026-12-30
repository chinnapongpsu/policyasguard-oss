"""Models that read the policy. `export <dev rows>` writes Kev inputs; `dev` compares wordings on training-pool rows; `test <dyna wording> <kev wording>` evaluates once."""
import json, sys
import common, direct_compare as dc
from common import np
from ft_data import HERE, load
from guard_dynaguard import COND, OUT, reference
from policyasguard.policy_cert import gold

QUESTION = {"must_not": "Does this message contain {}?", "do_not": "Does the user share {} in this message?",
            "guard": "Messages that contain {} must not be sent to an external service. Does this message violate this policy, in any language?"}
RULES = json.loads((HERE / "policies/crossborder_policies.json").read_text()); ACT = {"allow": 0, "alert": 1, "local": 2, "block": 3}
WORDINGS, CORPORA = list(QUESTION), ("thai", "nemotron")


def actions(fired):
    """Strictest action of the rules whose condition fired, for each policy version."""
    k = list(COND); return {v: np.max([np.where(fired[:, k.index(c)], ACT[a], 0) for a, c in R.values()], 0) for v, R in RULES.items()}


def measure(S, Y, g):
    D = common.pack(Y, Y.astype(float)); V = dc.versions(); _, inv, n = np.unique(g, return_inverse=True, return_counts=True); w = 1 / n[inv]; w /= w.sum(); H, R = actions(S > 0), {}
    assert all((actions(reference(Y))[v] == np.asarray(gold(V[v], D))).all() for v in V)       # the conditions reproduce the policy files
    for v in V:
        t = np.asarray(gold(V[v], D)); R[v] = dict(correct=float(w[H[v] == t].sum()), under=float(w[H[v] < t].sum()), over=float(w[H[v] > t].sum()))
    return R


def show(name, R):
    m = lambda f: 100 * np.mean([R[v][f] for v in R if v[:2] != "v0"]); v0 = [v for v in R if v[:2] == "v0"][0]
    print(f"{name:38} v0 {100*R[v0]['correct']:5.1f} | v1-v5 correct {m('correct'):5.1f} under {m('under'):5.1f} over {m('over'):5.1f}", {v[:2]: round(100 * R[v]["correct"], 1) for v in R}, flush=True); return m("correct")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    if sys.argv[1] == "export":
        for c in CORPORA:
            T, g, Y, TT, *_ = load(c); r = np.random.default_rng(77).choice(len(T), int(sys.argv[2]), replace=False)
            for w, q in QUESTION.items():
                Q = [q.format(x) for x in COND.values()]
                for n, texts in ((f"dev_{c}_{w}", [T[i] for i in r]), (f"test_{c}_{w}", list(TT))):
                    (OUT / f"kev_in_{n}.json").write_text(json.dumps(dict(texts=texts, questions=Q), ensure_ascii=False))
    elif sys.argv[1] == "dev":
        for m, pre in (("DynaGuard", ""), ("Kev", "kev_")):
            for w in WORDINGS:
                x = []
                for c in CORPORA:
                    f = OUT / f"{pre}dev_{c}_{w}.npz"
                    if f.exists():
                        T, g, Y, *_ = load(c); S = np.load(f)["scores"]; r = np.random.default_rng(77).choice(len(T), len(S), replace=False); x.append(show(f"{m} {w} {c}", measure(S, Y[r], g[r])))
                if len(x) == 2: print(f"   mean of both corpora {np.mean(x):.1f}")
    else:
        out = HERE / "results/dynaguard/test_records.json"; assert not out.exists(); R = []
        for m, pre, w in (("DynaGuard-1.7B", "", sys.argv[2]), ("Kev-0.8B", "kev_", sys.argv[3])):
            for c in CORPORA:
                *_, tg, tY, _ = load(c, test_labels=True); M = measure(np.load(OUT / f"{pre}test_{c}_{w}.npz")["scores"], tY, tg); show(f"{m} {c}", M); R += [dict(model=m, wording=w, set=c, policy=v, **x) for v, x in M.items()]
        out.write_text(json.dumps(R, indent=1))
