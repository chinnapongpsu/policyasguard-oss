"""PolicyAsGuard certifier: choose detector thresholds for one policy and certify its under-enforcement rate.

Data are dicts with
  attrs  : fact -> bool array   (gold attributes)
  scores : fact -> float array  (detector scores in [0, 1])
  ctx    : var  -> str array    (exact request context)

The gold decision of ANY policy is computed from attrs, so a new or edited policy is
certified with no new labels.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .lang import F, T, U, decide

GRID = (0.0, 0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.12, 0.2, 0.3, 0.45)


def n_rows(data):
    return len(next(iter(data["attrs"].values())))


def take(data, idx):
    return {k: {a: v[idx] for a, v in d.items()} for k, d in data.items()}


def gold(policy, data):
    env = {a: np.where(v, T, F) for a, v in data["attrs"].items()}
    env.update(data["ctx"])
    return decide(policy, env)[1]


def params(policy):
    """Threshold parameters the policy's risk depends on: (fact, polarity) of detected facts."""
    return sorted(p for p in policy.polarities() if policy.facts[p[0]] == "detected")


def thresholds(policy, levels, ref):
    """Map per-parameter error levels to score thresholds using reference data.

    (a,'+') level e -> lo_a = e-quantile of scores of gold-positive examples
                       (about e of true positives fall below and are read as F)
    (a,'-') level e -> hi_a = (1-e)-quantile of scores of gold-negative examples
                       (about e of true negatives rise above and are read as T)
    Level 0 means never commit: lo = -inf, hi = +inf.
    """
    th = {}
    for fact, kind in policy.facts.items():
        if kind == "known":
            continue
        s, y = ref["scores"][fact], ref["attrs"][fact]
        lo, hi = None, None
        e = levels.get((fact, "+"))
        if e is not None:
            lo = -np.inf if e <= 0 or not y.any() else float(np.quantile(s[y], min(e, 1.0)))
        e = levels.get((fact, "-"))
        if e is not None:
            hi = np.inf if e <= 0 or y.all() else float(np.quantile(s[~y], 1 - min(e, 1.0)))
        if lo is None and hi is None:
            lo = hi = 0.5
        elif hi is None:
            hi = max(lo, 0.5)
        elif lo is None:
            lo = min(hi, 0.5)
        th[fact] = (min(lo, hi), hi)
    return th


def estimate(policy, data, th):
    """Three-valued attribute estimates: score < lo -> F, score >= hi -> T, else U."""
    env = dict(data["ctx"])
    for fact, kind in policy.facts.items():
        s = data["scores"][fact]
        if kind == "known":
            env[fact] = np.where(s >= 0.5, T, F)
        else:
            lo, hi = th[fact]
            env[fact] = np.where(s < lo, F, np.where(s >= hi, T, U))
    return env


def evaluate(policy, data, th, joint=False):
    """Counts for the two errors.

    joint=False: under-enforcement rate among requests needing protection.  joint=True: among all requests.
    """
    g = gold(policy, data)
    lo, hi = decide(policy, estimate(policy, data, th))
    protected = g > policy.default_rank
    n = len(g) if joint else int(protected.sum())
    k = int((hi[protected] < g[protected]).sum())
    return {
        "k": k, "n": n,
        "leak": k / n if n else 0.0,
        "over": float((hi > g).mean()),
        "uncertain": float((lo != hi).mean()),
    }


def binom_cdf(k, n, p):
    """P(Bin(n, p) <= k), exact."""
    if n == 0:
        return 1.0
    if p <= 0:
        return 1.0
    total = 0.0
    for i in range(0, k + 1):
        total += math.exp(math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
                          + i * math.log(p) + (n - i) * math.log1p(-p))
    return min(total, 1.0)


def allocate(policy, opt, alpha, margin=0.7, grid=GRID, max_iter=60, joint=False):
    """Risk allocation on the optimisation split.

    Minimise over-protection subject to empirical under-enforcement rate <= margin * alpha.
    Over-protection is not monotone in the levels (a threshold pushed past the point
    where the classes separate starts misreading the other class), so this searches:
    1. the best single level shared by all parameters, then
    2. coordinate moves of one parameter one grid step up or down, while they help.
    """
    ps = params(policy)

    def stats(ix):
        return evaluate(policy, opt, thresholds(policy, {p: grid[i] for p, i in ix.items()}, opt), joint)

    def better(s, ref):
        return ref is None or (s["over"], s["leak"]) < (ref["over"], ref["leak"])

    idx, cur = {p: 0 for p in ps}, None
    for g in range(len(grid)):
        trial = {p: g for p in ps}
        s = stats(trial)
        if s["leak"] <= margin * alpha and better(s, cur):
            idx, cur = trial, s
    for _ in range(max_iter):
        best = None
        for p in ps:
            for step in (-1, 1):
                j = idx[p] + step
                if not 0 <= j < len(grid):
                    continue
                trial = {**idx, p: j}
                s = stats(trial)
                if s["leak"] <= margin * alpha and better(s, cur) and (best is None or better(s, best[1])):
                    best = (trial, s)
        if best is None:
            break
        idx, cur = best
    return {p: grid[i] for p, i in idx.items()}


def uniform(policy, level=0.3):
    return {p: level for p in params(policy)}


@dataclass
class Certificate:
    policy: str
    alpha: float
    delta: float
    scale: float
    thresholds: dict
    k: int
    n: int
    p_value: float
    certified: bool        # False -> fell back to the fully conservative setting

    def summary(self):
        state = "CERTIFIED" if self.certified else "NOT CERTIFIED (conservative fallback)"
        return (f"{self.policy}: {state}; leak <= {self.alpha} with confidence "
                f"{1 - self.delta:.2f}; calibration {self.k}/{self.n} leaks, p={self.p_value:.4f}")


def certify(policy, opt, cal, alpha=0.05, delta=0.05, levels=None, steps=24, max_scale=1.5, joint=False):
    """Fixed-sequence testing along a path from fully conservative to `levels` and beyond.

    The path is fixed using only `opt`; `cal` is used only for the tests, so the
    returned thresholds satisfy  P(under-enforcement rate > alpha) <= delta  over the draw of `cal`.
    """
    levels = allocate(policy, opt, alpha, joint=joint) if levels is None else levels
    chosen = (0.0, thresholds(policy, {p: 0.0 for p in levels}, opt), 0, 0, 1.0)
    certified, best_over = False, None
    for s in np.linspace(max_scale / steps, max_scale, steps):
        th = thresholds(policy, {p: min(e * s, 0.95) for p, e in levels.items()}, opt)
        ev = evaluate(policy, cal, th, joint)
        pval = binom_cdf(ev["k"], ev["n"], alpha)   # H0: under-enforcement rate >= alpha
        if pval > delta:
            break
        # every setting passed so far is certified simultaneously, so picking the
        # one with the least over-protection among them keeps the guarantee
        if best_over is None or ev["over"] < best_over:
            chosen, certified, best_over = (float(s), th, ev["k"], ev["n"], pval), True, ev["over"]
    s, th, k, n, pval = chosen
    return Certificate(policy.name, alpha, delta, s, th, k, n, pval, certified)
