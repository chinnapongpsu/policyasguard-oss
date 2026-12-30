"""Single-request latency on the integrated GPU, on the texts used by latency.py: 220 Thai dev texts, the first 20 as warm-up.
E5 scores all facts in one pass. DynaGuard scores the five conditions as one batch, with tokenisation included.
Usage: latency_guards.py <out dir>; then guard_kev_latency.py in Kev's environment."""
import contextlib, io, json, sys, time
from pathlib import Path
import torch
import guard_dynaguard as G, guard_eval
from common import HERE, np, read
from policyasguard.detector import Detector
out = Path(sys.argv[1]); T = read("dev")[0]; r = np.random.default_rng(0)
r.choice(22079, 220, replace=False)          # one earlier draw, kept so that the texts match the first latency measurement
X = [T[i] for i in r.choice(len(T), 220, replace=False)]
(out / "kev_latency_in.json").write_text(json.dumps({"texts": X, "questions": json.loads((HERE / "results/dynaguard/kev_in_test_thai_must_not.json").read_text())["questions"]}))
def run(f):
    a = []
    for x in X:
        t = time.perf_counter(); f(x); a.append(1e3 * (time.perf_counter() - t))
    a = a[20:]; return {"n": len(a), "p50": round(float(np.percentile(a, 50)), 1), "p95": round(float(np.percentile(a, 95)), 1)}
d = Detector(HERE / "models/encoder.pt", "mps"); res = {"e5": run(lambda x: d.score([x]))}; print(res, flush=True)
tok, net = G.model()
def dyna(x):
    with contextlib.redirect_stdout(io.StringIO()):
        G.score(tok, net, [G.prompt(tok, "do_not", c, x) for c in G.COND])
res["dynaguard"] = run(dyna); res["e5_after"] = run(lambda x: d.score([x]))
(out / "guards_mps.json").write_text(json.dumps(res)); print(res, flush=True)
