"""Single-request latency of the shipped guard: tokenise + encoder, then thresholds + rules. Texts: Thai validation texts."""
import json, platform, sys, time
import torch
from common import HERE, np, policies, read
from policyasguard.detector import Detector
from policyasguard.lang import decide
from policyasguard.policy_cert import estimate

dev = sys.argv[1]
threads = int(sys.argv[2]) if len(sys.argv) > 2 else 1
torch.set_num_threads(threads)
d = Detector(HERE / "models/encoder.pt", dev)
net = next(v for v in vars(d).values() if isinstance(v, torch.nn.Module)); used = next(net.parameters()).device.type
params = sum(p.numel() for p in net.parameters())
cert = json.loads((HERE / "models/certificate.json").read_text())
from policyasguard.fact_cert import at_margin
from common import FACTS
th = at_margin(FACTS, cert.get("margin", 3.75)); P = policies()["base"]
r = np.random.default_rng(0); out = {}
r.choice(22079, 220, replace=False)          # one earlier draw, kept so that the texts match the reported measurement
for name, T in (("thai_synthetic", read("dev")[0]),):
    X = [T[i] for i in r.choice(len(T), 220, replace=False)]; a, b = [], []
    for i, x in enumerate(X):
        t0 = time.perf_counter(); s = d.score([x])[0]; t1 = time.perf_counter()
        D = {"attrs": {}, "scores": {k: s[:, j] for j, k in enumerate(FACTS)}, "ctx": {}}; decide(P, estimate(P, D, th)); t2 = time.perf_counter()
        if i >= 20:
            a.append(1e3 * (t1 - t0)); b.append(1e3 * (t2 - t1))
    q = lambda v: {k: round(float(np.percentile(v, p)), 2) for k, p in (("p50", 50), ("p95", 95), ("p99", 99))}
    out[name] = {"n": len(a), "median_chars": int(np.median([len(x) for x in X])), "detector_ms": q(a), "rules_ms": q(b), "total_ms": q(np.add(a, b))}
res = {"device": used, "machine": platform.machine(), "parameters": params, "threads": torch.get_num_threads(), "torch": torch.__version__, "results": out}
(HERE / f"results/latency/{dev}_{threads}t.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res))
