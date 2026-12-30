# Reproducibility package

Code, policies, saved scores and result records for the article. The two public corpora are not redistributed.

## Rebuild from the archived results

Run the following commands in the extracted package root with Python and NumPy. These checks use no GPU, model downloads or private data. The v4 check averages the four remaining revisions equally. The bootstrap uses 10,000 paired test-group resamples and seed 0.

```bash
python tests/test_policyasguard.py
python experiments/ft_tables.py generated
python experiments/ft_remap.py table generated
python experiments/guard_tables.py generated
python experiments/direct_tables.py generated
python experiments/review_tables.py > generated/S12-S14.tex
python experiments/calibration_options.py table
python experiments/check_v4.py
```

Section 5.6 uses the aggregate measurements in `results/latency/policy_update.json`. The original per-request timing trace is not included. The policy-update script checks version consistency during the policy reference read and replays the decision from the scores before writing the summary.

## Commands by analysis

| Article item | Source | Command |
| --- | --- | --- |
| Main experiment, all tables | `results/ft/` | `python experiments/ft_tables.py generated` |
| Renamed outputs, table | `results/ft/` | `python experiments/ft_remap.py table generated` (without arguments it recomputes the records from the scores) |
| Main experiment, training | datasets (below) | `bash experiments/ft_run.sh`, then `python experiments/ft_embed.py` |
| Main experiment, evaluation | training output | `python experiments/ft_compare.py {pool,test}` (`test` stops if a result exists) |
| Models that read the rules, table | `results/dynaguard/` | `python experiments/guard_tables.py generated` |
| Models that read the rules, scores | datasets, model weights | `python experiments/guard_eval.py export 150`, `bash experiments/guard_dev.sh`, `bash experiments/guard_test.sh`, then `python experiments/guard_eval.py test do_not must_not` and `python experiments/guard_tables.py extra` |
| Section 5.3, v4 sensitivity analysis | Fine-tuned and natural-language model records | `python experiments/check_v4.py` |
| Other tables with results | `results/` | `python experiments/direct_tables.py generated` |
| First evaluation, held-out | embeddings (below) | `python experiments/direct_compare.py {thai,nemotron} pool` |
| First evaluation, test | embeddings (below) | `python experiments/direct_compare.py {thai,nemotron} test` (stops if a result exists) |
| Border policy versions, fine-tuned detectors | saved scores | `python experiments/direct_finetuned.py` |
| Spread across splits | `results/ft/` | `python experiments/spread.py` |
| Tables S12-S14 | `results/ft/` | `python experiments/review_tables.py` |
| Per-fact margins and truncation rule | saved scores, training output, datasets | `python experiments/margin_per_fact.py` (reads the stored result if it exists) |
| Table 11, Table S15, bootstrap intervals, flagged requests | `results/ft/calibration_options.json` | `python experiments/calibration_options.py table` (without the argument it recomputes the records from the scores) |
| Policy updates during operation | datasets, prototype weights (below) | `python experiments/policy_update.py` |
| Latency of E5, DynaGuard and Kev | datasets, model weights | `python experiments/latency_guards.py results/latency`, then `guard_kev_latency.py` in Kev's environment |
| 35 policies, DistilBERT and mmBERT | saved scores | `python experiments/models_compare.py {distilmbert,mmbert} thai pool` |

## Recompute from scores or train again

Use a separate extraction for new runs. Keep the archived results intact. In the working copy, move aside the specific output files that you intend to recreate. For example, the main test and the natural-language model evaluations stop if `results/ft/test.json` or `results/dynaguard/test_records.json`, respectively, already exists. Use one argument at a time for each brace-delimited choice in the table, first pool and then test.

For training, install the dependencies below in `.venv` at the package root. Activate this environment before using Python commands. The training and guard scripts use cached models. Before going offline, use the Hugging Face client to cache the pinned encoder and DynaGuard revisions for the runs you need. For example, with network access enabled:

```bash
hf download intfloat/multilingual-e5-small --revision 614241f622f53c4eeff9890bdc4f31cfecc418b3
hf download distilbert/distilbert-base-multilingual-cased --revision 45c032ab32cc946ad88a166f7cb282f58c753c2e
hf download jhu-clsp/mmBERT-small --revision abc32620dd4f6ab06f5fbe905dc25f310618e09f
hf download tomg-group-umd/DynaGuard-1.7B --revision 83708458832a0731c59724497d8696dbd4a972a0
```

After generating the main scores and test records, run `python experiments/margin_per_fact.py` to create the six token truncation masks in `results/ft/truncated_*.npy` before running `python experiments/calibration_options.py` without the table argument. The margin script regenerates its records only if the working copy of `results/ft/margin_per_fact.json` is absent. The masks require the public datasets and tokenisers even when reading those stored records.

Requirements: `requirements.txt`. Run `python tests/test_policyasguard.py` first.

Data: place `train.jsonl`, `dev.jsonl` and `test.jsonl` of `Datchthana/thai-pdpa-pii-synthetic` (revision c28d0cc) in `data/`, and the two Parquet files of
`nvidia/Nemotron-PII` (revision b70ffaf) in `data/nemotron/` as `train.parquet` and `test.parquet`. SHA-256 of the files used:

```
cdb2a93e43a948179cf8a947e7304a966fec61e04ece8a9f815e07e6d13e225b  data/train.jsonl
60d81f86031f4d61fb290aaef6452bd3830085fa03dc6bcd1797289cf5fceeac  data/dev.jsonl
79175ce8cd8a0e32b25b72a68c4e937c4f6155b81d966b16943a7dc221ec7dbb  data/test.jsonl
1a4b0512ecb5370f0992d29d0f9c07351e6de13f0d7ea33bb18cecb984780247  data/nemotron/test.parquet
9cb1a88c339ab84ddbc35ccdde4f6bb713300f5585881f9e02b8db1e0dfdbece  data/nemotron/train.parquet
```

Embeddings are too large to include. `python experiments/direct_embed.py` rebuilds them from the released encoders and needs an Apple GPU.

Kev uses its own checkout (release kev-1.0) with an executable `.venv/bin/python` in `../external/kev`. To use a different checkout, set `KEV_DIR` to its absolute path. Prepare the Kev and base model revisions in Table 4 using Kev's environment before running offline. Export the inputs before running either guard script. To time Kev after latency_guards.py, run the following from the package root:

```bash
root="$PWD"
(cd "${KEV_DIR:-../external/kev}" && .venv/bin/python "$root/experiments/guard_kev_latency.py" "$root/results/latency/kev_latency_in.json" "$root/results/latency/kev_mps.json")
```

 `experiments/dynaguard_prompt.json` is copied from the DynaGuard repository (MIT licence).
The scores of the fine-tuned models in the main experiment are too large to include. Fine-tuning on a GPU is not exactly reproducible, so a new training run can give different scores.
Scripts that prepare or score data expect the environment in `.venv` and an Apple GPU. The tables need neither.

The latency and policy-update scripts need the prototype files `models/encoder.pt` and `models/certificate.json`. Create the weights with `python experiments/train_encoder.py --seeds 0 --save-weights --out results/encoder_new`, create the `models` directory, copy `results/encoder_new/0.pt` to `models/encoder.pt`, and create the certificate with `python -m policyasguard.cli calibrate rows.jsonl --weights models/encoder.pt --out models/certificate.json`, where each row holds `text`, `facts` and `group` for texts not used in training. Before timing Kev, run `python experiments/guard_eval.py export 150`, which writes the question file. New runs can yield different scores and timings.

## Policy names

The border is the organisational border between internal systems and an external LLM. The actions `allow` and `alert` let a request leave, `local` keeps it inside the organisation and `block` stops it. Some file names and version keys, such as `crossborder_policies.json` and `v1_adequacy_lost`, keep earlier working names because the saved results refer to them. The rules are those listed in the article. `policies/border_v0.pg` to `border_v5.pg` hold the same rules in the policy language.
