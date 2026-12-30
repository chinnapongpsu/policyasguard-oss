"""Fine-tune multilingual-e5-small as a multi-label fact detector; save scores per split seed.

Fits on the same 35% of templates as common.split (seed 5000+s). AUC is logged on the opt split only.
"""
import argparse, os, time
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
import json
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from transformers import AutoModel, AutoTokenizer
from common import FACTS, HERE as ROOT, SPANS

MODEL, REV = "intfloat/multilingual-e5-small", "614241f622f53c4eeff9890bdc4f31cfecc418b3"


def read_raw():
    rows = []
    for s in ("train", "dev"):
        for line in (ROOT / f"data/{s}.jsonl").open(encoding="utf-8"):
            r = json.loads(line)
            t = r["state"] if isinstance(r["state"], str) else json.dumps(r["state"], ensure_ascii=False)
            kinds = {p["type"] for p in r["meta"]["pii_spans"]}
            rows.append((t, r["meta"]["template_id"] or r["id"], [bool(kinds & set(SPANS[a])) for a in FACTS]))
    t, g, y = zip(*rows)
    return list(t), np.array(g), np.array(y)


class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = AutoModel.from_pretrained(MODEL, revision=REV)
        self.head = torch.nn.Linear(2 * self.enc.config.hidden_size, len(FACTS))

    def forward(self, ids, mask):
        h = self.enc(input_ids=ids, attention_mask=mask).last_hidden_state
        m = mask.unsqueeze(-1)
        mean = (h * m).sum(1) / m.sum(1)
        top = h.masked_fill(m == 0, -1e4).max(1).values
        return self.head(torch.cat([mean, top], -1))


def batches(idx, lens, size, rng=None):
    if rng is not None:                       # shuffle, then bucket by length to limit padding
        idx = rng.permutation(idx)
        idx = np.concatenate([c[np.argsort(lens[c])] for c in np.array_split(idx, max(1, len(idx) // (size * 8)))])
    else:
        idx = idx[np.argsort(lens[idx])]
    bs = [idx[i:i + size] for i in range(0, len(idx), size)]
    return [bs[i] for i in rng.permutation(len(bs))] if rng is not None else bs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--out", default=str(ROOT / "results/encoder_new"))
    ap.add_argument("--max-steps", type=int, default=0, help="stop early without saving; for timing")
    ap.add_argument("--save-weights", action="store_true")
    a = ap.parse_args()
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    if dev == "mps":
        torch.mps.set_per_process_memory_fraction(.6)   # fail rather than swap
    text, group, Y = read_raw()
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REV)
    enc = tok(text, truncation=True, max_length=512)["input_ids"]
    lens = np.array([len(x) for x in enc])
    print("tokens p50/p95/max", np.percentile(lens, [50, 95, 100]), "truncated", int((lens == 512).sum()), flush=True)

    def batch(b):
        n = min(512, -(-lens[b].max() // 64) * 64)      # few distinct shapes, so MPS can reuse buffers
        ids = torch.full((len(b), int(n)), tok.pad_token_id)
        for i, j in enumerate(b):
            ids[i, :lens[j]] = torch.tensor(enc[j])
        return ids.to(dev), (ids != tok.pad_token_id).long().to(dev)

    def score(net, idx):
        net.eval()
        out = np.zeros((len(idx), len(FACTS)))
        pos = {j: i for i, j in enumerate(idx)}
        with torch.no_grad():
            for b in batches(idx, lens, 16):
                out[[pos[j] for j in b]] = torch.sigmoid(net(*batch(b)).float()).cpu().numpy()
        return out

    os.makedirs(a.out, exist_ok=True)
    for seed in a.seeds:
        t0 = time.time()
        torch.manual_seed(seed)
        r = np.random.default_rng(5000 + seed)
        gs = r.permutation(np.unique(group))
        n_fit = int(.35 * len(gs))
        g2 = gs[n_fit:]
        fit = np.flatnonzero(np.isin(group, gs[:n_fit]))
        opt = np.flatnonzero(np.isin(group, g2[:int(.23 * len(g2))]))
        net = Net().to(dev)
        o = torch.optim.AdamW([{"params": net.enc.parameters(), "lr": 5e-5}, {"params": net.head.parameters(), "lr": 1e-3}], weight_decay=.01)
        total = a.epochs * len(batches(fit, lens, 16))
        sch = torch.optim.lr_scheduler.LambdaLR(o, lambda s: min((s + 1) / (.1 * total), max(0., (total - s) / (.9 * total))))
        rng = np.random.default_rng(seed)
        step = 0
        for ep in range(a.epochs):
            net.train()
            tot = 0.
            for b in batches(fit, lens, 16, rng):
                b = b[np.argsort(lens[b])]
                k = max(1, 2048 // (-(-int(lens[b].max()) // 64) * 64))   # at most ~2048 tokens per pass; gradients accumulate
                loss = 0.
                for c in (b[i:i + k] for i in range(0, len(b), k)):
                    part = torch.nn.functional.binary_cross_entropy_with_logits(net(*batch(c)), torch.tensor(Y[c], dtype=torch.float32, device=dev)) * (len(c) / len(b))
                    part.backward()
                    loss += part.detach()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
                o.step(); sch.step(); o.zero_grad()
                tot += loss.item() * len(b)
                step += 1
                if dev == "mps" and torch.mps.driver_allocated_memory() > 5e9:
                    torch.mps.empty_cache()
                if step % 20 == 0:
                    gb = torch.mps.driver_allocated_memory() / 1e9 if dev == "mps" else 0
                    print(f"step {step}/{total} {time.time()-t0:.0f}s gpu {gb:.1f}GB", flush=True)
                if a.max_steps and step >= a.max_steps:
                    return
            if ep % 3 == 2 or ep == a.epochs - 1:
                s = score(net, opt)
                print(f"seed {seed} ep {ep+1} loss {tot/len(fit):.4f} opt AUC", [round(roc_auc_score(Y[opt, i], s[:, i]), 4) for i in range(len(FACTS))], f"{time.time()-t0:.0f}s", flush=True)
        np.savez(f"{a.out}/{seed}.npz", scores=score(net, np.arange(len(text))), seed=seed)
        if a.save_weights:
            torch.save({k: v.half().cpu() if v.is_floating_point() else v.cpu() for k, v in net.state_dict().items()}, f"{a.out}/{seed}.pt")
        del net, o
        torch.mps.empty_cache() if dev == "mps" else None
        print(f"seed {seed} saved {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
