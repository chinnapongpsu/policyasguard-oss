"""Policy updates while requests are being served. Four client threads send requests to one E5 detector on the integrated GPU (one request at a time).
In alternate 6-second blocks, an updater replaces the policy every 100 ms: read the file, parse and validate it, check fact coverage, swap one reference.
Each request takes one reference to the guard after scoring and decides with it. Afterwards every decision is checked against the update log and recomputed.
Usage: policy_update.py"""
import json, tempfile, threading, time
from pathlib import Path
import torch
from common import FACTS, HERE, np, read
from policyasguard.detector import Detector
from policyasguard.guard import Guard, load_policy
CLIENTS, BLOCK, EVERY, PAIRS = 4, 6., .1, 4
cert = json.loads((HERE / "models/certificate.json").read_text()); tmp = Path(tempfile.mkdtemp()); files = []
for n, rules in json.loads((HERE / "policies/crossborder_policies.json").read_text()).items():
    f = tmp / f"{n}.policy"; files.append(f)
    f.write_text("\n".join([f"policy {n}", *(f"fact {a} : detected" for a in FACTS), "default allow", *(f"rule {k} : {act} when {c}" for k, (act, c) in rules.items())]))
det = Detector(HERE / "models/encoder.pt", "mps"); T = read("dev")[0]; X = [T[i] for i in np.random.default_rng(0).choice(len(T), 400, replace=False)]
for x in X[:40]: det.score([x])
now = time.perf_counter; gpu = threading.Lock(); live = (0, Guard(load_policy(files[0]), cert)); log = [(0, -1., -1., files[0], 0.)]; done = []; stop = threading.Event()


def client(k, block):
    i = k
    while not stop.is_set():
        t0 = now()
        with gpu:
            s, cut = det.score([X[i % len(X)]])
        a = now(); ver, g = live; b = now()                        # one read of one reference
        r = g.decide({f: float(s[0, j]) for j, f in enumerate(FACTS)}, truncated=bool(cut[0]))
        done.append((block, t0, now(), a, b, ver, r["action"], s[0], bool(cut[0]))); i += CLIENTS


def updater():
    global live
    while not stop.wait(EVERY):
        n = log[-1][0] + 1; f = files[n % len(files)]; t0 = now(); g = Guard(load_policy(f), cert); a = now(); live = (n, g); b = now(); log.append((n, a, b, f, b - t0))


for block in range(2 * PAIRS):
    stop.clear(); th = [threading.Thread(target=client, args=(k, block)) for k in range(CLIENTS)] + ([threading.Thread(target=updater)] if block % 2 else [])
    for t in th: t.start()
    time.sleep(BLOCK); stop.set()
    for t in th: t.join()
guards = {f: Guard(load_policy(f), cert) for f in files}; stale = wrong = 0
start, end = np.array([l[1] for l in log]), np.array([l[2] for l in log])
for _, _, _, a, b, ver, act, s, cut in done:
    oldest, newest = int(np.searchsorted(end, a, side="right")) - 1, int(np.searchsorted(start, b, side="right")) - 1     # versions in force between a and b
    stale += not oldest <= ver <= newest
    wrong += guards[log[ver][3]].decide({f: float(s[j]) for j, f in enumerate(FACTS)}, truncated=cut)["action"] != act
out = {"clients": CLIENTS, "updates": len(log) - 1, "stale_version": int(stale), "wrong_action": int(wrong), "update_ms": {p: round(1e3 * float(np.percentile([l[4] for l in log[1:]], q)), 2) for p, q in (("p50", 50), ("p95", 95), ("max", 100))}}
for name, m in (("static", 0), ("updating", 1)):
    d = [r for r in done if r[0] % 2 == m]; l = [1e3 * (r[2] - r[1]) for r in d]
    out[name] = {"requests": len(d), "per_s": [round(sum(r[0] == b for r in d) / BLOCK) for b in range(m, 2 * PAIRS, 2)], "p50": round(float(np.percentile(l, 50)), 1), "p95": round(float(np.percentile(l, 95)), 1)}
(HERE / "results/latency/policy_update.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
