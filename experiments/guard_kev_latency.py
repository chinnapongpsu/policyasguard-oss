"""Single-request latency of Kev-0.8B: the five conditions of one text are sent in one call. Usage (Kev's environment): guard_kev_latency.py <in.json> <out.json>"""
import json, os, sys, time
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np
import torch
from kev.checkpoint import LoadOptions
from kev.predictors import LocalPredictor
from kev.suite import SERVING_CONTEXT
d = json.load(open(sys.argv[1])); P = LocalPredictor("jaredpalmer/kev-0.8b@v1.0", "mps", LoadOptions(dtype=torch.bfloat16, backend="mlx"), context=SERVING_CONTEXT); a = []
L = os.environ.get("KEV_DUMMY_LABEL") == "1"
for t in d["texts"]:
    s = time.perf_counter(); P({"state": t, "questions": {str(j): {"type": "noul", "instructions": q, "label": L, "src": "guard"} for j, q in enumerate(d["questions"])}}); a.append(1e3 * (time.perf_counter() - s))
a = a[20:]; r = {"kev": {"n": len(a), "p50": round(float(np.percentile(a, 50)), 1), "p95": round(float(np.percentile(a, 95)), 1)}}; json.dump(r, open(sys.argv[2], "w")); print(r)
