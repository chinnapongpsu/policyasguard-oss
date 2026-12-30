"""Runtime: fact scores -> true/false/unknown -> explicit rules -> action."""
import json
from pathlib import Path

import numpy as np

from .lang import ACTIONS, F, RANK, T, U, PolicyError, decide, load


def load_policy(path):
    ps = load([Path(path).read_text(encoding="utf-8")])
    return next(iter(ps.values()))


def save_certificate(path, cert, facts, weights_sha256):
    Path(path).write_text(json.dumps({"alpha": cert.alpha, "delta": cert.delta, "certified": cert.certified, "errors": cert.k, "n": cert.n,
               "margin": cert.margin if cert.certified else None, "facts": list(facts), "weights_sha256": weights_sha256,
               "thresholds": {a: list(t) for a, t in cert.thresholds.items()} if cert.certified else None},
              indent=1))


class Guard:
    def __init__(self, policy, certificate):
        unknown = [a for a, _ in policy.polarities() if a not in certificate["facts"]]
        if unknown:
            raise PolicyError(f"facts not covered by the certificate: {sorted(set(unknown))}")
        self.policy, self.cert = policy, certificate

    def decide(self, scores, context=None, truncated=False):
        """scores: fact -> [0, 1]. Unknown facts are resolved to the stricter action."""
        th = self.cert["thresholds"]
        env = dict(context or {})
        for a in self.cert["facts"]:
            lo, hi = th[a] if th else (-np.inf, np.inf)
            s = scores[a]
            env[a] = T if s >= hi else F if s < lo and not truncated else U   # unread text cannot prove absence
        lo, hi = (int(x) for x in decide(self.policy, env))
        return {"action": ACTIONS[hi], "uncertain": lo != hi, "facts": {a: ("false", "unknown", "true")[env[a]] for a in self.cert["facts"]}}
