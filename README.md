# PolicyAsGuard

A local, programmable guardrail for requests to an external large language model (LLM). A compact detector labels facts in the text, and an editable policy selects the action.

```text
request → fact scores → true / false / unknown → policy rules → allow / alert / local / block
```

`allow` and `alert` let a request leave the organisation, `alert` after a transfer check. `local` keeps processing inside the organisation and `block` stops the request. When an unknown fact could make a rule apply, the guardrail takes the stricter action and sets a flag.

This repository accompanies *Guardrails for External LLM Use under Changing Policies: A Comparison of Action Remapping, Fact-Based Rule Editing and Retraining*.

## Quick start

Use Python 3.11 or later from the repository root. These commands need only NumPy.

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install .
policyasguard check policies/example.pg
policyasguard diff policies/border_v0.pg policies/border_v3.pg
policyasguard remap policies/border_v0.pg policies/border_v2.pg
python tests/test_policyasguard.py
```

## Choose how to update a policy

1. Run `policyasguard remap old.pg new.pg`. If it returns a mapping, the new policy can be implemented by remapping the old actions. If `keeps_order` is true, the original under-enforcement bound carries over under the assumptions in Section 3.5 of the article.
2. If it returns `null` and the detector already labels the required facts, edit the rules. `policyasguard diff` lists the fact combinations whose action changes. A fact-level calibration still applies.
3. If the policy needs a new fact, update the detector and calibrate again.

`policies/border_v0.pg` to `border_v5.pg` are the versions in Table 3. Remapping is possible for v2 and v5.

## Write a policy

```text
policy example
fact name : detected
fact health : detected
fact credential : detected
default allow
rule personal : local when name and health
rule secret : block when credential
```

Conditions support `and`, `or`, `not`, `unless` and parentheses. The strictest applicable action wins, so rule order has no effect. The caller handles routing and enforcement.

## Calibrate and decide

Text input needs a trained detector (`python -m pip install '.[detector]'`). Model weights are not included. [REPRODUCIBILITY.md](REPRODUCIBILITY.md) explains how to train them.

```bash
policyasguard calibrate rows.jsonl --weights models/encoder.pt --out models/certificate.json
policyasguard decide policies/border_v0.pg --weights models/encoder.pt --cert models/certificate.json --text "..."
```

Each line of `rows.jsonl` holds `text`, `facts` (a list of fact names) and `group`. Use texts that were not used for training. The bound assumes correct labels and independent groups drawn from the deployment distribution.

## Contents

| Path | Contents |
| --- | --- |
| `policyasguard/` | Rule parser, three-valued evaluation, policy comparison, calibration, detector and command line |
| `policies/` | Example, border policy versions and the 35-policy study |
| `experiments/` | Training, evaluation, latency and table scripts |
| `results/` | Saved scores and records used for the tables |
| `tests/` | Unit tests |

## Limits

The evaluation used synthetic Thai and English texts and hypothetical policy versions. Test the detector and the calibration on your own requests before use.

## Licence

[MIT](LICENSE). The datasets and pretrained models are distributed separately under their own licences.
