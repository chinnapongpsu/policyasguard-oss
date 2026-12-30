import json, sys, unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from policyasguard.fact_cert import at_margin, certify_facts, certify_policy_margin, wrong
from policyasguard.guard import Guard, load_policy
from policyasguard.lang import PolicyError, decide, load, remap, semantics, worlds
from policyasguard.policy_cert import estimate, gold

A = ["a", "b", "c", "d"]


def policy(rng):
    rules = []
    for i in range(rng.integers(1, 5)):
        lit = [("not " if rng.random() < .3 else "") + x for x in rng.permutation(A)[:rng.integers(1, 5)]]
        c = f" {rng.choice(['and', 'or'])} ".join(lit)
        if rng.random() < .4:
            c = f"({c}) unless {rng.choice(A)}"
        rules.append(f"rule r{i} : {rng.choice(['alert', 'local', 'block'])} when {c}")
    return load(["\n".join(["policy p", *(f"fact {x} : detected" for x in A), "default allow", *rules])])["p"]


def data(rng, n, sep=3.):
    Y = rng.random((n, 4)) < .3
    L = (2 * Y - 1) * sep + rng.normal(0, 2, (n, 4))
    return {"attrs": dict(zip(A, Y.T)), "scores": dict(zip(A, (1 / (1 + np.exp(-L))).T)), "ctx": {}}


class Tests(unittest.TestCase):
    def test_leak_implies_wrong_fact(self):
        rng, seen = np.random.default_rng(0), 0
        for _ in range(300):
            p, D, th = policy(rng), data(rng, 400, 1.), at_margin(A, rng.uniform(0, 3))
            leak = decide(p, estimate(p, D, th))[1] < gold(p, D)
            seen += np.sum(leak)
            self.assertFalse((leak & ~wrong(D, th)).any())
        self.assertGreater(seen, 100)                    # the check is not vacuous

    def test_certificate_validity(self):
        """Over many calibration draws, P(W) exceeds alpha at most about delta of the time."""
        rng = np.random.default_rng(1)
        big, bad, N = data(rng, 100_000), 0, 400
        true = {}
        for _ in range(N):
            c = certify_facts(data(rng, 174), A)
            if c.certified:
                true.setdefault(c.margin, wrong(big, c.thresholds).mean())
                bad += true[c.margin] > .05
        self.assertLessEqual(bad / N, .05 + 3 * (.05 * .95 / N) ** .5)

    def test_small_sample_is_not_certified(self):
        rng = np.random.default_rng(2)
        self.assertFalse(certify_facts(data(rng, 58, 20.), A).certified)
        self.assertTrue(certify_facts(data(rng, 59, 20.), A).certified)

    def test_uncertified_guard_is_conservative_and_uncovered_fact_is_rejected(self):
        root = Path(__file__).resolve().parents[1]
        p = load_policy(root / "policies/pdpa_default.pg")
        facts = list(p.facts)
        r = Guard(p, {"facts": facts, "thresholds": None}).decide({a: 0. for a in facts})
        self.assertEqual((r["action"], r["uncertain"]), ("block", True))
        with self.assertRaises(PolicyError):
            Guard(p, {"facts": facts[1:], "thresholds": None})

    def test_truncated_text_cannot_prove_absence(self):
        p = load_policy(Path(__file__).resolve().parents[1] / "policies/pdpa_default.pg")
        cert = {"facts": list(p.facts), "thresholds": {a: (.1, .9) for a in p.facts}}
        z = {a: 0. for a in p.facts}
        self.assertEqual(Guard(p, cert).decide(z)["action"], "allow")
        self.assertEqual(Guard(p, cert).decide(z, truncated=True)["action"], "block")

    def test_border_policies_match_the_study_and_only_v2_and_v5_can_be_remapped(self):
        root = Path(__file__).resolve().parents[1] / "policies"
        V = {f"v{i}": load_policy(root / f"border_v{i}.pg") for i in range(6)}
        for name, rules in json.loads((root / "crossborder_policies.json").read_text()).items():
            self.assertEqual({k: [r.action for r in V[name[:2]].rules if r.name == k] for k in rules}, {k: [a] for k, (a, _) in rules.items()})
            src = "\n".join([f"policy {name}", *(f"fact {a} : detected" for a in V["v0"].facts), "default allow", *(f"rule {k} : {a} when {c}" for k, (a, c) in rules.items())])
            env, _, _ = worlds(V["v1"], V[name[:2]])
            self.assertTrue(np.array_equal(semantics(load([src])[name], env), semantics(V[name[:2]], env)))
        m = {v: remap(V["v0"], V[v]) for v in V if v != "v0"}
        self.assertEqual([v for v in m if m[v]], ["v2", "v5"])
        self.assertEqual((m["v2"][0]["local"], m["v2"][1], m["v5"][0]["local"], m["v5"][1]), ("block", True, "alert", True))

    def test_remap_is_exact_and_an_order_preserving_map_keeps_the_bound(self):
        rng, rank, seen = np.random.default_rng(3), {a: i for i, a in enumerate(("allow", "alert", "local", "block"))}, [0, 0]
        for _ in range(600):
            p, q = policy(rng), policy(rng); r = remap(p, q); env, _, _ = worlds(p, q)
            a, b = np.broadcast_arrays(semantics(p, env), semantics(q, env))
            exists = all(len(set(b[a == x].tolist())) == 1 for x in set(a.tolist()))
            self.assertEqual(r is not None, exists)
            if r:
                g = np.array([rank[r[0][x]] for x in rank]); self.assertTrue((g[a] == b).all()); seen[0] += 1
                if r[1]:
                    seen[1] += 1; A_ = np.arange(4)[:, None]; self.assertFalse(((g[A_] < b) & ~(A_ < a)).any())
        self.assertGreater(min(seen), 20)

    def test_example_in_the_article(self):
        p = load_policy(Path(__file__).resolve().parents[1] / "policies/example.pg")
        self.assertEqual([int(decide(p, dict(zip(("name", "health", "credential"), e)))[1]) for e in ((0, 2, 0), (2, 2, 0), (2, 1, 0), (0, 0, 2))], [0, 2, 2, 3])


if __name__ == "__main__":
    unittest.main()
