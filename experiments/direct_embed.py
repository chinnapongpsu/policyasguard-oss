"""Frozen encoders, used as released: mean and maximum pooled last hidden states. No encoder weight is trained."""
import sys, time
import torch
from transformers import AutoModel, AutoTokenizer
import common, nemo_data
from common import HERE, np

MODELS = {"e5": ("intfloat/multilingual-e5-small", "614241f622f53c4eeff9890bdc4f31cfecc418b3"),
          "distilmbert": ("distilbert/distilbert-base-multilingual-cased", "45c032ab32cc946ad88a166f7cb282f58c753c2e"),
          "mmbert": ("jhu-clsp/mmBERT-small", "abc32620dd4f6ab06f5fbe905dc25f310618e09f")}


def texts(corpus):
    if corpus == "thai":
        return list(common.read("train", "dev")[0]) + list(common.read("test")[0])
    c = nemo_data.corpus()                      # test labels are not read
    return list(c[0]) + list(c[3])


if __name__ == "__main__":
    torch.mps.set_per_process_memory_fraction(.6)
    out = HERE / "results/direct/embeddings"; out.mkdir(parents=True, exist_ok=True)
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
