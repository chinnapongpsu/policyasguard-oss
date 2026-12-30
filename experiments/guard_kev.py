"""Kev-0.8B as a guardrail that reads each policy condition as a yes/no question. Runs in Kev's own environment (external/kev), without project imports.
Usage: guard_kev.py <input.json: {texts, questions}> <output.npz>. Scores are log-odds of the answer yes, with the temperature that ships with the model."""
import json, os, sys, time
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np
import torch
from kev.checkpoint import LoadOptions
from kev.predictors import LocalPredictor
from kev.suite import SERVING_CONTEXT
d = json.load(open(sys.argv[1])); assert not os.path.exists(sys.argv[2])
P = LocalPredictor("jaredpalmer/kev-0.8b@v1.0", "mps", LoadOptions(dtype=torch.bfloat16, backend="mlx"), context=SERVING_CONTEXT)
LABEL = os.environ.get("KEV_DUMMY_LABEL") == "1"         # the loader requires a label field; a constant is supplied and does not affect the scores
S, t0 = [], time.time()
for i, t in enumerate(d["texts"]):
    r = P({"state": t, "questions": {str(j): {"type": "noul", "instructions": q, "label": LABEL, "src": "guard"} for j, q in enumerate(d["questions"])}})["probabilities"]
    yes = [r[str(j)].get("true", r[str(j)].get("yes")) for j in range(len(d["questions"]))]
    if i == 0: print("answer keys", list(r["0"]), flush=True)
    S.append([np.log(max(p, 1e-9) / max(1 - p, 1e-9)) for p in yes])
    if (i + 1) % 200 == 0: print(f"{i+1}/{len(d['texts'])} {time.time()-t0:.0f}s", flush=True)
np.savez(sys.argv[2], scores=np.array(S)); print(f"done {len(S)} texts {time.time()-t0:.0f}s", flush=True)
