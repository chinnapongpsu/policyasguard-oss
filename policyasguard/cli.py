"""python -m policyasguard.cli {check,diff,remap,calibrate,decide} ..."""
import argparse, json, sys
from pathlib import Path

from .guard import Guard, load_policy, save_certificate
from .lang import dead_rules, diff, remap


def main(argv=None):
    ap = argparse.ArgumentParser(prog="policyasguard")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("check", help="parse a policy and list rules that never matter"); p.add_argument("policy")
    p = sub.add_parser("diff", help="fact combinations whose action changes between two policies"); p.add_argument("old"); p.add_argument("new")
    p = sub.add_parser("remap", help="check whether a new policy can be implemented by remapping the actions of the old one"); p.add_argument("old"); p.add_argument("new")
    p = sub.add_parser("calibrate", aliases=["certify"], help="fact-level calibration from labelled JSONL: {text, facts: [..], group}")
    p.add_argument("data"); p.add_argument("--weights", required=True); p.add_argument("--out", required=True)
    p.add_argument("--alpha", type=float, default=.05); p.add_argument("--delta", type=float, default=.05); p.add_argument("--seed", type=int, default=0)
    p = sub.add_parser("decide", help="decide on one text, or on stdin")
    p.add_argument("policy"); p.add_argument("--weights", required=True); p.add_argument("--cert", required=True); p.add_argument("--text")
    a = ap.parse_args(argv)
    if a.cmd == "check":
        pol = load_policy(a.policy)
        print(json.dumps({"policy": pol.name, "rules": len(pol.rules), "dead_rules": dead_rules(pol)}, ensure_ascii=False))
    elif a.cmd == "diff":
        d = diff(load_policy(a.old), load_policy(a.new))
        print(f"{len(d)} fact combinations change")
        for x in d[:20]:
            print(json.dumps(x, ensure_ascii=False))
    elif a.cmd == "remap":
        m = remap(load_policy(a.old), load_policy(a.new))
        print(json.dumps({"remap": m and m[0], "keeps_order": m and m[1]}))
    else:
        import numpy as np
        from .detector import FACTS, Detector, sha256
        if a.cmd in ("calibrate", "certify"):
            from .fact_cert import certify_facts
            rows = [json.loads(x) for x in Path(a.data).read_text(encoding="utf-8").splitlines() if x.strip()]
            bad = {f for r in rows for f in r["facts"]} - set(FACTS)
            if bad:
                sys.exit(f"unknown facts: {sorted(bad)}")
            groups = {}
            for r in rows:
                groups.setdefault(r["group"], []).append(r)
            rng = np.random.default_rng(a.seed)
            rows = [g[rng.integers(len(g))] for g in groups.values()]      # one row per independent source
            S, _ = Detector(a.weights).score([r["text"] for r in rows])
            Y = np.array([[f in r["facts"] for f in FACTS] for r in rows])
            c = certify_facts({"attrs": dict(zip(FACTS, Y.T)), "scores": dict(zip(FACTS, S.T))}, FACTS, a.alpha, a.delta)
            save_certificate(a.out, c, FACTS, sha256(a.weights))
            print(f"certified={c.certified} errors={c.k}/{c.n} margin={c.margin}")
        else:
            cert = json.loads(Path(a.cert).read_text())
            if cert["weights_sha256"] != sha256(a.weights):
                sys.exit("certificate was issued for different weights")
            guard = Guard(load_policy(a.policy), cert)
            S, cut = Detector(a.weights).score([a.text if a.text is not None else sys.stdin.read()])
            print(json.dumps(guard.decide(dict(zip(FACTS, S[0])), truncated=bool(cut[0])), ensure_ascii=False))


if __name__ == "__main__":
    main()
