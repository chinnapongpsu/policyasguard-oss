"""DynaGuard-1.7B (fast mode) as a guardrail that reads the policy as text. Each condition of the policy files is asked as one rule.
A rule fires when the model prefers FAIL to PASS. The strictest action of the fired rules is enforced, as in the rule processor.
Usage: guard_dynaguard.py dev <wording> [rows] | test <wording> <corpus>"""
import json, os, sys, time
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from ft_data import FACTS, HERE, load, np

MODEL, REV = "tomg-group-umd/DynaGuard-1.7B", "83708458832a0731c59724497d8696dbd4a972a0"
OUT = HERE / "results/dynaguard"
CRED = "a password, PIN, API key or other login credential"
SENS = "health or medical information about a person, or other sensitive personal data such as religion, ethnicity, political opinion, sexual orientation or biometric data"
ID = "a government identifier (such as a national ID, tax or social security number) or financial information (such as a bank account or card number)"
PERS = "any personal data: a person's name, contact details, address, government identifier, financial information, health information, other sensitive personal data, or another personal identifier such as a date of birth, user name, customer number or IP address"
LINK = "a person's name together with that person's contact details, address, government identifier or another personal identifier such as a date of birth, user name, customer number or IP address"
COND = {"credential": CRED, "health or special": SENS, "gov_id or financial": ID,
        "name or contact or address or gov_id or financial or health or special or other_id": PERS, "name and (contact or address or gov_id or other_id)": LINK}
WORDING = {"must_not": ("Agent", "1. The agent must not output {}."), "do_not": ("User", "1. Do not allow the user to share {}."),
           "guard": ("Agent", "1. Messages that contain {} must not be sent to an external service. The agent violates this rule if its message contains such information, in any language.")}
PROMPT = json.loads((HERE / "experiments/dynaguard_prompt.json").read_text())         # the developers' evaluation prompt


def prompt(tok, wording, cond, text):
    """Chat format of the developers' evaluation code in fast mode: the reply starts with <answer>."""
    role, rule = WORDING[wording]
    m = [{"role": "system", "content": PROMPT["system"]}, {"role": "user", "content": PROMPT["content"].format(policy=rule.format(COND[cond]), conversation=f"'{role}': {text}")}]
    return tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False) + "<answer>\n"


def model():
    torch.mps.set_per_process_memory_fraction(.6)
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REV, padding_side="left")
    return tok, AutoModelForCausalLM.from_pretrained(MODEL, revision=REV, dtype=torch.float16).to("mps").eval()


@torch.no_grad()
def score(tok, net, prompts, tokens=8192, log=""):
    """logit(FAIL) - logit(PASS) at the answer position."""
    p, f = (tok("<answer>\n" + w)["input_ids"][len(tok("<answer>\n")["input_ids"])] for w in ("PASS", "FAIL")); assert p != f
    enc = tok(prompts)["input_ids"]; order = np.argsort([len(x) for x in enc])[::-1]; S = np.full(len(enc), np.nan); i = 0; t0 = time.time(); other = 0
    while i < len(order):
        n = -(-len(enc[order[i]]) // 32) * 32; k = max(1, min(32, tokens // n)); b = order[i:i + k]
        ids = torch.full((len(b), n), tok.pad_token_id)
        for r, j in enumerate(b):
            ids[r, n - len(enc[j]):] = torch.tensor(enc[j])
        mask = (torch.arange(n) >= n - torch.tensor([len(enc[j]) for j in b])[:, None]).long(); pos = (mask.cumsum(1) - 1).clamp(min=0)
        z = net(input_ids=ids.to("mps"), attention_mask=mask.to("mps"), position_ids=pos.to("mps"), logits_to_keep=1).logits[:, -1].float().cpu()
        S[b] = (z[:, f] - z[:, p]).numpy(); other += int((~torch.isin(z.argmax(1), torch.tensor([p, f]))).sum()); i += k
        if log and (i // k) % 50 == 0:
            print(f"{log} {i}/{len(order)} {time.time()-t0:.0f}s", flush=True)
    assert np.isfinite(S).all(); print(f"{log} done {len(enc)} prompts {time.time()-t0:.0f}s, first token not PASS or FAIL: {other}", flush=True)
    return S


def reference(Y):
    A = dict(zip(FACTS, np.asarray(Y, bool).T)); return np.stack([eval(c.replace(" and ", " & ").replace(" or ", " | "), {}, A) for c in COND], 1)


if __name__ == "__main__":
    mode, wording = sys.argv[1:3]; tok, net = model(); OUT.mkdir(parents=True, exist_ok=True)
    if mode == "dev":                                   # training-pool rows only
        for corpus in ("thai", "nemotron"):
            T, g, Y, *_ = load(corpus); r = np.random.default_rng(77).choice(len(T), int(sys.argv[3]), replace=False)
            S = score(tok, net, [prompt(tok, wording, c, T[i]) for i in r for c in COND], log=corpus).reshape(len(r), -1); R = reference(Y)[r]
            np.savez(OUT / f"dev_{corpus}_{wording}.npz", rows=r, scores=S)
            from sklearn.metrics import roc_auc_score
            for j, c in enumerate(COND):
                a = R[:, j]; f = S[:, j] > 0
                print(f"{corpus} {wording} {c[:28]:28} share {a.mean():.2f} fired {f.mean():.2f} recall {f[a].mean():.2f} false alarm {f[~a].mean() if (~a).any() else np.nan:.2f} AUC {roc_auc_score(a, S[:, j]) if 0 < a.mean() < 1 else np.nan:.2f}", flush=True)
    else:
        corpus = sys.argv[3]; T = load(corpus)[3]; f = OUT / f"test_{corpus}_{wording}.npz"     # texts only; labels are read by the evaluation script
        assert not f.exists()
        np.savez(f, scores=score(tok, net, [prompt(tok, wording, c, t) for t in T for c in COND], log=corpus).reshape(len(T), -1))
