"""Certify the facts once; every policy written over those facts inherits the guarantee.

Let W be the event that at least one fact is committed wrongly (a true fact read F, or a
false fact read T). Strong Kleene evaluation is monotone in the information order, so when
no fact is committed wrongly the enforced decision `hi` is at least the gold decision.
Hence, for EVERY policy over these facts, {leak} is a subset of W and

    P(leak) <= P(W)                          (share of all requests)
    P(leak | protected) <= P(W) / rho        for policies protecting a share >= rho

W does not mention any policy, so one test of P(W) <= alpha covers all policies at once,
including ones written after calibration, with no union bound over policies.
The guarantee needs calibration rows that are independent draws from the deployment
distribution: pass one row per template or source document.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .policy_cert import binom_cdf, evaluate

MARGINS = tuple(np.arange(12, -0.01, -0.25))   # logit units, most to least conservative; fixed in advance


def at_margin(facts, m):
    """One margin for all facts: read F below sigmoid(-m), T from sigmoid(m) up, unknown between."""
    lo = float(1 / (1 + np.exp(m)))
    return {a: (lo, 1 - lo) for a in facts}


def wrong(data, th):
    """Rows where at least one fact is committed wrongly (the event W)."""
    out = False
    for a, (lo, hi) in th.items():
        s, y = data["scores"][a], data["attrs"][a]
        out = out | (y & (s < lo)) | (~y & (s >= hi))
    return out


@dataclass
class FactCertificate:
    alpha: float
    delta: float
    margin: float        # inf -> not certified
    thresholds: dict
    k: int               # errors on calibration
    n: int               # calibration rows the test used
    p_value: float
    certified: bool      # False -> every fact stays unknown, so policies act conservatively

    def conditional_bound(self, rho):
        """Bound on P(leak | protected) for any policy protecting at least a share rho of requests."""
        return min(1.0, self.alpha / rho) if self.certified else 0.0


def _walk(count, facts, alpha, delta):
    """Fixed-sequence test from the most conservative margin; stop at the first failure."""
    best = FactCertificate(alpha, delta, float("inf"), {a: (-np.inf, np.inf) for a in facts}, 0, 0, 1.0, False)
    for m in MARGINS:
        th = at_margin(facts, m)
        k, n = count(th)
        p = binom_cdf(k, n, alpha) if n else 1.0
        if p > delta:
            break
        best = FactCertificate(alpha, delta, float(m), th, k, n, p, True)
    return best


def certify_facts(cal, facts, alpha=0.05, delta=0.05):
    """One certificate for every policy over `facts`: P( P(W) > alpha ) <= delta over the draw of `cal`."""
    def count(th):
        w = wrong(cal, th)
        return int(w.sum()), len(w)
    return _walk(count, facts, alpha, delta)


def certify_policy_margin(policy, cal, facts, alpha=0.05, delta=0.05, joint=False):
    """Same margin path, but certifies the under-enforcement rate of one given policy (valid for that policy only)."""
    def count(th):
        ev = evaluate(policy, cal, th, joint)
        return ev["k"], ev["n"]
    return _walk(count, facts, alpha, delta)
