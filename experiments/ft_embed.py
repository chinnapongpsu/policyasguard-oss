"""Frozen-encoder vectors for the fine-tuning study (Nemotron-PII test sample B). Same extraction as direct_embed.py."""
import sys, time
import torch
from transformers import AutoModel, AutoTokenizer
from direct_embed import MODELS
from ft_data import HERE, load, np


def texts(corpus):
    x = load(corpus)                            # test labels are not returned
    return list(x[0]) + list(x[3])


if __name__ == "__main__":
    torch.mps.set_per_process_memory_fraction(.6)
    out = HERE / "results/ft/embeddings"; out.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[1:] or MODELS:
        m, r = MODELS[name]; tok = AutoTokenizer.from_pretrained(m, revision=r); net = AutoModel.from_pretrained(m, revision=r).float().to("mps").eval()
        for corpus in ("thai", "nemotron"):
            f = out / f"{name}_{corpus}.npy"
            if f.exists():
                continue
            t0 = time.time(); enc = tok(texts(corpus), truncation=True, max_length=512)["input_ids"]; lens = np.array([len(x) for x in enc]); order = np.argsort(lens); X = None
            with torch.no_grad():
                for i in range(0, len(order), 32):
                    b = order[i:i + 32]; n = int(min(512, -(-lens[b].max() // 64) * 64)); ids = torch.full((len(b), n), tok.pad_token_id)
                    for j, k in enumerate(b):
                        ids[j, :lens[k]] = torch.tensor(enc[k])
                    mask = (torch.arange(n)[None] < torch.tensor(lens[b])[:, None]).long()
                    h = net(input_ids=ids.to("mps"), attention_mask=mask.to("mps")).last_hidden_state; q = mask.to("mps").unsqueeze(-1)
                    v = torch.cat([(h * q).sum(1) / q.sum(1), h.masked_fill(q == 0, -1e4).max(1).values], -1).cpu().numpy()
                    X = np.zeros((len(order), v.shape[1]), "float32") if X is None else X; X[b] = v
            assert np.isfinite(X).all(); np.save(f, X); print(name, corpus, X.shape, f"{time.time()-t0:.0f}s", flush=True)
