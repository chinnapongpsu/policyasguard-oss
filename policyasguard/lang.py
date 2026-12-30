"""PolicyAsGuard language: syntax, three-valued semantics, policy composition, static analysis.

Truth values are encoded as integers so the same code evaluates one request or a
whole numpy batch:  F = 0,  U = 1 (unknown),  T = 2.
Strong Kleene logic is then  and = min,  or = max,  not x = 2 - x.
"""
from __future__ import annotations

import itertools
import re
from dataclasses import dataclass, field, replace

import numpy as np

ACTIONS = ("allow", "alert", "local", "block")  # total order, least to most restrictive
RANK = {a: i for i, a in enumerate(ACTIONS)}
F, U, T = 0, 1, 2


class PolicyError(Exception):
    pass


# ---------------------------------------------------------------- formulas
@dataclass(frozen=True)
class Fact:
    name: str


@dataclass(frozen=True)
class Ctx:
    var: str
    val: str
    negated: bool = False


@dataclass(frozen=True)
class Not:
    x: object


@dataclass(frozen=True)
class And:
    xs: tuple


@dataclass(frozen=True)
class Or:
    xs: tuple


def k3(node, env):
    """Strong Kleene value of a formula. env maps fact -> {0,1,2}, context var -> str."""
    if isinstance(node, Fact):
        return env[node.name]
    if isinstance(node, Ctx):
        eq = np.asarray(env[node.var]) == node.val
        return np.where(eq != node.negated, T, F)
    if isinstance(node, Not):
        return 2 - k3(node.x, env)
    vals = [k3(x, env) for x in node.xs]
    op = np.minimum if isinstance(node, And) else np.maximum
    out = vals[0]
    for v in vals[1:]:
        out = op(out, v)
    return out


def polarity(node, positive=True, out=None):
    """Set of (fact, '+'|'-') occurrences. '+' = not under an odd number of negations."""
    out = set() if out is None else out
    if isinstance(node, Fact):
        out.add((node.name, "+" if positive else "-"))
    elif isinstance(node, Not):
        polarity(node.x, not positive, out)
    elif isinstance(node, (And, Or)):
        for x in node.xs:
            polarity(x, positive, out)
    return out


# ---------------------------------------------------------------- policies
@dataclass(frozen=True)
class Rule:
    name: str
    action: str
    cond: object
    floor: bool = False
    cite: str = ""


@dataclass
class Policy:
    name: str
    parent: str | None = None
    facts: dict = field(default_factory=dict)      # name -> 'detected' | 'known'
    contexts: dict = field(default_factory=dict)   # var  -> tuple of values
    rules: list = field(default_factory=list)
    overrides: list = field(default_factory=list)
    default: str | None = None

    @property
    def default_rank(self):
        return RANK[self.default or "allow"]

    def polarities(self):
        out = set()
        for r in self.rules:
            polarity(r.cond, True, out)
        return out


def decide(policy, env):
    """Return (lo, hi) action ranks.

    hi = join of the default and every rule that possibly fires (value != F)
    lo = join of the default and every rule that definitely fires (value == T)
    The enforced decision is hi; lo != hi means it was taken under uncertainty.
    """
    lo = hi = policy.default_rank
    for r in policy.rules:
        v = k3(r.cond, env)
        rank = RANK[r.action]
        hi = np.maximum(hi, np.where(v >= U, rank, 0))
        lo = np.maximum(lo, np.where(v == T, rank, 0))
    return lo, hi


# ---------------------------------------------------------------- parser
_TOKEN = re.compile(r'"[^"]*"|!=|[=():|]|[A-Za-z_฀-๿][\w.฀-๿]*')
_KEYWORDS = {"and", "or", "not", "when", "unless"}


def _tokens(line):
    pos, out = 0, []
    line = line.strip()
    while pos < len(line):
        if line[pos].isspace():
            pos += 1
            continue
        m = _TOKEN.match(line, pos)
        if not m:
            raise PolicyError(f"unexpected character {line[pos]!r} in: {line}")
        out.append(m.group())
        pos = m.end()
    return out


class _Expr:
    def __init__(self, toks):
        self.t, self.i = toks, 0

    def peek(self):
        return self.t[self.i] if self.i < len(self.t) else None

    def take(self, expected=None):
        tok = self.peek()
        if tok is None or (expected and tok != expected):
            raise PolicyError(f"expected {expected or 'a term'}, got {tok!r}")
        self.i += 1
        return tok

    def parse(self):
        node = self.or_()
        if self.peek() is not None:
            raise PolicyError(f"unexpected {self.peek()!r}")
        return node

    def or_(self):
        xs = [self.and_()]
        while self.peek() == "or":
            self.take()
            xs.append(self.and_())
        return xs[0] if len(xs) == 1 else Or(tuple(xs))

    def and_(self):
        xs = [self.unary()]
        while self.peek() == "and":
            self.take()
            xs.append(self.unary())
        return xs[0] if len(xs) == 1 else And(tuple(xs))

    def unary(self):
        tok = self.take()
        if tok == "not":
            return Not(self.unary())
        if tok == "(":
            node = self.or_()
            self.take(")")
            return node
        if tok in _KEYWORDS or not (tok[0].isalpha() or tok[0] == "_" or "฀" <= tok[0] <= "๿"):
            raise PolicyError(f"unexpected {tok!r}")
        if self.peek() in ("=", "!="):
            op = self.take()
            return Ctx(tok, self.take().strip('"'), negated=(op == "!="))
        return Fact(tok)


def _split(toks, sep):
    parts, cur = [], []
    for t in toks:
        if t == sep:
            parts.append(cur)
            cur = []
        else:
            cur.append(t)
    parts.append(cur)
    return parts


def _rule(toks, floor):
    name, rest = toks[0], toks[1:]
    cite = ""
    if rest and rest[0].startswith('"'):
        cite, rest = rest[0].strip('"'), rest[1:]
    if len(rest) < 4 or rest[0] != ":" or rest[2] != "when" or rest[1] not in RANK:
        raise PolicyError(f"rule {name}: expected ': <action> when <condition>'")
    parts = _split(rest[3:], "unless")
    cond = _Expr(parts[0]).parse()
    for exc in parts[1:]:
        cond = And((cond, Not(_Expr(exc).parse())))
    return Rule(name, rest[1], cond, floor, cite)


def parse(text):
    """Parse one policy file into an unresolved Policy."""
    p = None
    for n, raw in enumerate(text.splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        try:
            toks = _tokens(line)
            head = toks[0]
            if head == "policy":
                p = Policy(toks[1], toks[3] if len(toks) > 2 and toks[2] == "extends" else None)
            elif p is None:
                raise PolicyError("file must start with 'policy <name>'")
            elif head == "fact":
                if toks[2] != ":" or toks[3] not in ("detected", "known"):
                    raise PolicyError("expected 'fact <name> : detected|known'")
                p.facts[toks[1]] = toks[3]
            elif head == "context":
                p.contexts[toks[1]] = tuple(t for t in toks[3:] if t != "|")
            elif head == "default":
                if toks[1] not in RANK:
                    raise PolicyError(f"unknown action {toks[1]!r}")
                p.default = toks[1]
            elif head == "floor" and toks[1] == "rule":
                p.rules.append(_rule(toks[2:], True))
            elif head == "rule":
                p.rules.append(_rule(toks[1:], False))
            elif head == "override":
                p.overrides.append(_rule(toks[1:], False))
            else:
                raise PolicyError(f"unknown statement {head!r}")
        except (PolicyError, IndexError) as e:
            raise PolicyError(f"line {n}: {e}") from None
    if p is None:
        raise PolicyError("empty policy")
    return p


def _check(node, p, rule):
    if isinstance(node, Fact):
        if node.name not in p.facts:
            raise PolicyError(f"rule {rule}: undeclared fact {node.name!r}")
    elif isinstance(node, Ctx):
        if node.var not in p.contexts or node.val not in p.contexts[node.var]:
            raise PolicyError(f"rule {rule}: bad context test {node.var}={node.val}")
    elif isinstance(node, Not):
        _check(node.x, p, rule)
    else:
        for x in node.xs:
            _check(x, p, rule)


def resolve(policy, registry=None):
    """Flatten inheritance. Floor rules of ancestors can never be overridden or removed."""
    registry = registry or {}
    if policy.parent is None:
        out = Policy(policy.name, None, dict(policy.facts), dict(policy.contexts),
                     list(policy.rules), [], policy.default or "allow")
        if policy.overrides:
            raise PolicyError("override needs a parent policy")
    else:
        if policy.parent not in registry:
            raise PolicyError(f"unknown parent policy {policy.parent!r}")
        base = resolve(registry[policy.parent], registry)
        rules = {r.name: r for r in base.rules}
        for o in policy.overrides:
            if o.name not in rules:
                raise PolicyError(f"override {o.name}: no such rule in {base.name}")
            if rules[o.name].floor:
                raise PolicyError(f"override {o.name}: floor rules cannot be overridden")
            rules[o.name] = o
        for r in policy.rules:
            if r.name in rules:
                raise PolicyError(f"rule {r.name}: name already used by {base.name}")
            rules[r.name] = r
        default = ACTIONS[max(base.default_rank, policy.default_rank)]
        out = Policy(policy.name, base.name, {**base.facts, **policy.facts},
                     {**base.contexts, **policy.contexts}, list(rules.values()), [], default)
    names = [r.name for r in out.rules]
    if len(names) != len(set(names)):
        raise PolicyError("duplicate rule names")
    for r in out.rules:
        _check(r.cond, out, r.name)
    return out


def load(texts):
    """Parse several policy sources and resolve all of them. Returns name -> Policy."""
    raw = {p.name: p for p in map(parse, texts)}
    return {name: resolve(p, raw) for name, p in raw.items()}


# ---------------------------------------------------------------- static analysis
def worlds(*policies, max_facts=18):
    """Every two-valued valuation of the facts and context variables the policies use."""
    facts = sorted({a for p in policies for a, _ in p.polarities()})
    if len(facts) > max_facts:
        raise PolicyError("too many facts to enumerate; use a solver")
    ctx = {}
    for p in policies:
        ctx.update(p.contexts)
    combos = list(itertools.product(*([(F, T)] * len(facts)), *ctx.values()))
    cols = list(zip(*combos)) if combos else []
    env = {a: np.array(cols[i]) for i, a in enumerate(facts)}
    env.update({v: np.array(cols[len(facts) + j]) for j, v in enumerate(ctx)})
    return env, facts, list(ctx)


def semantics(policy, env):
    return decide(policy, env)[1]


def diff(old, new):
    """Valuations whose decision changes between two policies, as readable records."""
    env, facts, ctx = worlds(old, new)
    a, b = semantics(old, env), semantics(new, env)
    out = []
    for i in np.flatnonzero(a != b):
        when = {x: bool(env[x][i] == T) for x in facts}
        when.update({v: str(env[v][i]) for v in ctx})
        out.append({"when": when, "old": ACTIONS[a[i]], "new": ACTIONS[b[i]]})
    return out


def remap(old, new):
    """Action map g with new = g(old) on every combination of facts, or None if no such map exists.

    Returns (g, keeps_order). If g keeps the order of the actions, a bound on under-enforcement for `old` also holds after remapping.
    Actions that `old` never selects are filled in without changing the order where possible.
    """
    env, _, _ = worlds(old, new)
    a, b = np.broadcast_arrays(semantics(old, env), semantics(new, env))
    g = {}
    for x, y in set(zip(a.ravel().tolist(), b.ravel().tolist())):
        if g.setdefault(x, y) != y:
            return None
    known = [g[x] for x in sorted(g)]
    keeps = known == sorted(known)
    for x in range(len(ACTIONS)):
        if x not in g:                                     # keep the action itself if the order allows it
            lo = max((g[k] for k in g if k < x), default=0)
            hi = min((g[k] for k in g if k > x), default=len(ACTIONS) - 1)
            g[x] = min(max(x, lo), hi) if keeps else x
    return {ACTIONS[x]: ACTIONS[g[x]] for x in range(len(ACTIONS))}, keeps


def dead_rules(policy):
    """Rules whose removal changes no decision (shadowed or unsatisfiable)."""
    env, _, _ = worlds(policy)
    full = semantics(policy, env)
    dead = []
    for r in policy.rules:
        rest = replace(policy, rules=[x for x in policy.rules if x is not r])
        if np.array_equal(semantics(rest, env), full):
            dead.append(r.name)
    return dead


def respects_floor(unit, base):
    """Check by enumeration that unit never decides below base's floor rules."""
    floor = replace(base, rules=[r for r in base.rules if r.floor])
    env, _, _ = worlds(unit, base)
    return bool(np.all(semantics(unit, env) >= semantics(floor, env)))
