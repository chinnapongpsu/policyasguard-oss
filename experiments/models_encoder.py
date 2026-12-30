"""Fine-tune another small multilingual encoder with the training settings of the E5 detector. One seed per process.
Test texts are scored without their labels."""
import argparse, os, time
import torch
import train_encoder as te
from transformers import AutoTokenizer
from models_data import CORPUS_FACTS, HERE, corpus, np, one_per_group, split

MODELS = {"distilmbert": ("distilbert/distilbert-base-multilingual-cased", "45c032ab32cc946ad88a166f7cb282f58c753c2e"),
          "mmbert": ("jhu-clsp/mmBERT-small", "abc32620dd4f6ab06f5fbe905dc25f310618e09f")}
EPOCHS = {"thai": 10}          # as for the E5 detector
ap = argparse.ArgumentParser()
ap.add_argument("model", choices=list(MODELS)); ap.add_argument("corpus", choices=list(CORPUS_FACTS)); ap.add_argument("seed", type=int); ap.add_argument("--max-steps", type=int, default=0)
a = ap.parse_args()
te.MODEL, te.REV = MODELS[a.model]
out = HERE / f"results/models/{a.model}_{a.corpus}"; out.mkdir(parents=True, exist_ok=True)
if (out / f"{a.seed}.npz").exists():
    raise SystemExit("exists")
te.FACTS = CORPUS_FACTS[a.corpus]; K = len(te.FACTS); dev = "mps"
torch.mps.set_per_process_memory_fraction(.6)
text, group, Y, ttext, _, _ = corpus(a.corpus)
tok = AutoTokenizer.from_pretrained(te.MODEL, revision=te.REV)
enc = tok(list(text) + list(ttext), truncation=True, max_length=512)["input_ids"]
lens = np.array([len(x) for x in enc])


def batch(b):
    n = int(min(512, -(-lens[b].max() // 64) * 64)); ids = torch.full((len(b), n), tok.pad_token_id)
    for i, j in enumerate(b):
        ids[i, :lens[j]] = torch.tensor(enc[j])
    return ids.to(dev), (ids != tok.pad_token_id).long().to(dev)


t0 = time.time(); torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
fit, opt, cal, ev = split(group, a.seed)
net = te.Net().float().to(dev)
o = torch.optim.AdamW([{"params": net.enc.parameters(), "lr": 5e-5}, {"params": net.head.parameters(), "lr": 1e-3}], weight_decay=.01)
total = EPOCHS[a.corpus] * len(te.batches(fit, lens, 16)); step = 0
sch = torch.optim.lr_scheduler.LambdaLR(o, lambda s: min((s + 1) / (.1 * total), max(0., (total - s) / (.9 * total))))
for ep in range(EPOCHS[a.corpus]):
    net.train()
    for b in te.batches(fit, lens, 16, rng):
        b = b[np.argsort(lens[b])]; k = max(1, 2048 // (-(-int(lens[b].max()) // 64) * 64))
        for c in (b[i:i + k] for i in range(0, len(b), k)):
            (torch.nn.functional.binary_cross_entropy_with_logits(net(*batch(c)), torch.tensor(Y[c], dtype=torch.float32, device=dev)) * (len(c) / len(b))).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        o.step(); sch.step(); o.zero_grad(); step += 1
        if torch.mps.driver_allocated_memory() > 5e9:
            torch.mps.empty_cache()
        if step % 50 == 0 or step == a.max_steps:
            print(f"{a.model} {a.corpus} seed {a.seed} step {step}/{total} {time.time()-t0:.0f}s mem {torch.mps.driver_allocated_memory()/1e9:.1f}", flush=True)
        if a.max_steps and step >= a.max_steps:
            raise SystemExit
del o; torch.mps.empty_cache()
need = np.r_[one_per_group(opt, group, a.seed), cal, ev, np.arange(len(text), len(enc))]
S = np.full((len(enc), K), np.nan); net.eval()
with torch.no_grad():
    for b in te.batches(need, lens, 32):
        S[b] = torch.sigmoid(net(*batch(b)).float()).cpu().numpy()
np.savez(out / f"tmp{a.seed}.npz", scores=S[:len(text)], test_scores=S[len(text):]); os.replace(out / f"tmp{a.seed}.npz", out / f"{a.seed}.npz")
print(f"{a.model} {a.corpus} seed {a.seed} saved {time.time()-t0:.0f}s", flush=True)
