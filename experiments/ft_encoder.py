"""Fine-tune one encoder for one target: `facts` (nine sigmoid outputs) or the action under one policy version (four softmax outputs).
Both targets use the same encoder, rows, order, epochs, learning rates and schedule. One process per run; test texts are scored without labels."""
import argparse, os, time
import torch
import train_encoder as te
from transformers import AutoTokenizer
import common
from direct_compare import versions
from direct_embed import MODELS
from ft_data import FACTS, HERE, load, np, one_per_group
from policyasguard.policy_cert import gold

EPOCHS = {"thai": 10, "nemotron": 3}
ap = argparse.ArgumentParser()
ap.add_argument("model", choices=list(MODELS)); ap.add_argument("corpus", choices=list(EPOCHS)); ap.add_argument("target"); ap.add_argument("seed", type=int); ap.add_argument("--max-steps", type=int, default=0)
a = ap.parse_args(); te.MODEL, te.REV = MODELS[a.model]
out = HERE / f"results/ft/{a.model}_{a.corpus}_{a.target}"; out.mkdir(parents=True, exist_ok=True)
if (out / f"{a.seed}.npz").exists():
    raise SystemExit("exists")
torch.mps.set_per_process_memory_fraction(.6); dev = "mps"
text, group, Y, ttext, _, _, split = load(a.corpus)
facts = a.target == "facts"
if facts:
    T, loss = Y.astype("float32"), torch.nn.functional.binary_cross_entropy_with_logits
else:
    T, loss = np.asarray(gold(versions()[a.target], common.pack(Y, Y.astype(float)))).astype("int64"), torch.nn.functional.cross_entropy
    te.FACTS = ["allow", "alert", "local", "block"]                 # sets the number of outputs
K = len(te.FACTS)
tok = AutoTokenizer.from_pretrained(te.MODEL, revision=te.REV)
enc = tok(list(text) + list(ttext), truncation=True, max_length=512)["input_ids"]; lens = np.array([len(x) for x in enc])


def batch(b):
    n = int(min(512, -(-lens[b].max() // 64) * 64)); ids = torch.full((len(b), n), tok.pad_token_id)
    for i, j in enumerate(b):
        ids[i, :lens[j]] = torch.tensor(enc[j])
    return ids.to(dev), (ids != tok.pad_token_id).long().to(dev)


t0 = time.time(); torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
fit, opt, cal, ev = split(group, a.seed); net = te.Net().float().to(dev)
o = torch.optim.AdamW([{"params": net.enc.parameters(), "lr": 5e-5}, {"params": net.head.parameters(), "lr": 1e-3}], weight_decay=.01)
total = EPOCHS[a.corpus] * len(te.batches(fit, lens, 16)); step = 0; tag = f"{a.model} {a.corpus} {a.target} seed {a.seed}"
sch = torch.optim.lr_scheduler.LambdaLR(o, lambda s: min((s + 1) / (.1 * total), max(0., (total - s) / (.9 * total))))
for ep in range(EPOCHS[a.corpus]):
    net.train()
    for b in te.batches(fit, lens, 16, rng):
        b = b[np.argsort(lens[b])]; k = max(1, 2048 // (-(-int(lens[b].max()) // 64) * 64))
        for c in (b[i:i + k] for i in range(0, len(b), k)):
            (loss(net(*batch(c)), torch.tensor(T[c], device=dev)) * (len(c) / len(b))).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.); o.step(); sch.step(); o.zero_grad(); step += 1
        if torch.mps.driver_allocated_memory() > 5e9:
            torch.mps.empty_cache()
        if step % 100 == 0 or step == a.max_steps:
            print(f"{tag} step {step}/{total} {time.time()-t0:.0f}s", flush=True)
        if a.max_steps and step >= a.max_steps:
            raise SystemExit
del o; torch.mps.empty_cache(); net.eval()
need = np.r_[one_per_group(opt, group, a.seed), cal, ev, np.arange(len(text), len(enc))]; S = np.full((len(enc), K), np.nan)
with torch.no_grad():
    for b in te.batches(need, lens, 32):
        z = net(*batch(b)).float(); S[b] = (torch.sigmoid(z) if facts else torch.softmax(z, -1)).cpu().numpy()
assert np.isfinite(S[need]).all()
np.savez(out / f"tmp{a.seed}.npz", scores=S[:len(text)], test_scores=S[len(text):]); os.replace(out / f"tmp{a.seed}.npz", out / f"{a.seed}.npz")
print(f"{tag} saved {time.time()-t0:.0f}s", flush=True)
