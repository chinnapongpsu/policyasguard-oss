"""Fact detector: multilingual-e5-small with a multi-label head. Returns a score in [0, 1] per fact."""
import hashlib, os
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
import numpy as np
import torch
from transformers import AutoConfig, AutoModel, AutoTokenizer

MODEL, REV = "intfloat/multilingual-e5-small", "614241f622f53c4eeff9890bdc4f31cfecc418b3"
FACTS = ["name", "contact", "address", "gov_id", "financial", "credential", "health", "special", "other_id"]


class Net(torch.nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        self.enc = (AutoModel.from_pretrained(MODEL, revision=REV) if pretrained
                    else AutoModel.from_config(AutoConfig.from_pretrained(MODEL, revision=REV)))
        self.head = torch.nn.Linear(2 * self.enc.config.hidden_size, len(FACTS))

    def forward(self, ids, mask):
        h = self.enc(input_ids=ids, attention_mask=mask).last_hidden_state
        m = mask.unsqueeze(-1)
        mean = (h * m).sum(1) / m.sum(1)
        top = h.masked_fill(m == 0, -1e4).max(1).values
        return self.head(torch.cat([mean, top], -1))


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class Detector:
    """Text beyond 512 tokens is not read; `score` reports which inputs were cut."""

    def __init__(self, weights, device=None):
        self.dev = device or ("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(MODEL, revision=REV)
        self.net = Net(pretrained=False)
        self.net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        self.net.float().eval().to(self.dev)

    def score(self, texts, size=16):
        ids = self.tok(list(texts), truncation=True, max_length=512)["input_ids"]
        full = [len(x) for x in self.tok(list(texts), truncation=False, verbose=False)["input_ids"]]
        out = np.zeros((len(ids), len(FACTS)))
        order = np.argsort([len(x) for x in ids])
        with torch.no_grad():
            for i in range(0, len(order), size):
                b = order[i:i + size]
                n = min(512, -(-max(len(ids[j]) for j in b) // 64) * 64)
                x = torch.full((len(b), n), self.tok.pad_token_id)
                for r, j in enumerate(b):
                    x[r, :len(ids[j])] = torch.tensor(ids[j])
                out[b] = torch.sigmoid(self.net(x.to(self.dev), (x != self.tok.pad_token_id).long().to(self.dev)).float()).cpu().numpy()
        return out, np.array(full) > 512
