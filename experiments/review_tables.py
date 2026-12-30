"""Supplementary Tables S12-S14 from stored records. Usage: review_tables.py > tables.tex"""
import contextlib, io, json
with contextlib.redirect_stdout(io.StringIO()):
    from spread import I, V, V0, f, per, seeds, np, HERE
M = [r for r in json.loads((HERE / "results/ft/margin_per_fact.json").read_text()) if not r["policy"].startswith("v0")]
NAME = {"e5": "E5 small", "distilmbert": "DistilBERT", "mmbert": "mmBERT small"}; CORP = {"thai": "Thai", "nemotron": "Nemotron"}
def table(cap, lab, cols, head, body, note):
    print("\\begin{table}[H]\n\\caption{%s}\n\\label{tab:%s}\n\\centering\n\\begin{adjustbox}{max width=\\linewidth}\n\\small\n\\begin{tabular}{%s}\n\\toprule\n%s\n\\midrule\n%s\n\\bottomrule\n\\end{tabular}\n\\end{adjustbox}\n\\par\\smallskip\\begin{minipage}{\\linewidth}\\footnotesize %s\\end{minipage}\n\\end{table}\n" % (cap, lab, cols, head, "\n".join(body), note))
B = []
for c in CORP:
    if B: B.append("\\midrule")
    for d in NAME:
        for st, n in (("frozen", "Before"), ("tuned", "After")):
            sd = lambda a: f"{a.std(ddof=1):.1f}"; has = (st, c, d, "direct_refit", V[0], seeds[0]) in I; A = ("direct_keep", "facts_rules", "direct_refit"); x = []
            x += [sd(per(st, c, d, a, "correct", [V0])) for a in A[:2]]
            for q in ("correct", "drift", "under"):
                x += [("--" if a == A[2] and not has else sd(per(st, c, d, a, "correct", [V0]) - per(st, c, d, a, "correct") if q == "drift" else per(st, c, d, a, q))) for a in (A[:2] if q == "drift" else A)]
            B.append(f"{CORP[c]} & {NAME[d]} & {n} & " + " & ".join(x) + " \\\\")
table("Standard deviations across splits", "sd", "lllrrrrrrrrrr",
      " & & & \\multicolumn{2}{c}{Original policy} & \\multicolumn{3}{c}{Correct after a change} & \\multicolumn{2}{c}{Drift} & \\multicolumn{3}{c}{Under-enforced after a change} \\\\\n\\cmidrule(lr){4-5}\\cmidrule(lr){6-8}\\cmidrule(lr){9-10}\\cmidrule(lr){11-13}\nCorpus & Encoder & Training & Direct & Facts & Direct & Facts & Refit & Direct & Facts & Direct & Facts & Refit \\\\", B,
      "Table~\\ref{tab:sd} gives the sample standard deviation across five splits, in percentage points, for each mean in Table~7 of the article. The splits share one reserved test set per corpus, so these values describe variation from sampling the training data and from training.")
ms = lambda d, arm, st, q, S=range(5, 15): f(np.array([100 * np.mean([r[q] for r in M if r["study"] == "calibration" and r["det"] == d and r["arm"] == arm and r["set"] == st and r["seed"] == s]) for s in S]))
B = []
for d in NAME:
    if B: B.append("\\midrule")
    for arm, n, k in (("none", "None", "--"), ("common", "Common margin", "302"), ("common_cal", "Common margin", "174"), ("per_fact", "Per fact, first design", "174"), ("scaled", "Per fact, second design", "174")):
        u = [np.mean([100 * r["under"] for r in M if r["study"] == "calibration" and r["det"] == d and r["arm"] == arm and r["set"] == "border/heldout" and r["seed"] == s]) for s in range(5, 15)]
        non = "--" if arm in ("none", "common", "common_cal") else f"{sum(next(r['t'] for r in M if r['study'] == 'calibration' and r['det'] == d and r['arm'] == arm and r['seed'] == s) is None for s in range(5, 15))}/10"
        B.append(f"{NAME[d]} & {n} & {k} & " + " & ".join(ms(d, arm, "border/heldout", q) for q in ("correct", "under", "over")) + f" & {ms(d, arm, '35/heldout', 'over')} & {non} \\\\")
table("Common and per-fact margins", "perfact", "lllrrrrr",
      " & & & \\multicolumn{3}{c}{Border policy versions} & 35 policies & \\\\\n\\cmidrule(lr){4-6}\\cmidrule(lr){7-7}\nEncoder & Margin & $n$ & Correct & Under & Over & Over & No margin \\\\", B,
      "Table~\\ref{tab:perfact} reports means over ten splits on held-out Thai groups, with standard deviations in parentheses. Both per-fact designs set the relative width for each fact and type of error on 128 optimisation groups and test one common scale on the other 174 groups, so the bound on $\\Pr[W]$ still applies. The width is the largest score distance from 0.5, on the logit scale, among the wrong labels for that fact. The first design scales these distances by a factor from 3 to 0. The second design follows the margin path of the article from 12 to 0 with relative widths between 0.5 and 1. We added the second design after the first often failed at its first step. \\emph{No margin} counts splits in which no setting passed and every fact stayed unknown.")
B = []; g = lambda c, d, arm, q: 100 * np.mean([r[q] for r in M if r["study"] == "main" and r["corpus"] == c and r["det"] == d and r["arm"] == arm])
for c in CORP:
    if B: B.append("\\midrule")
    for d in NAME:
        cut = 100 * next(r["cut"] for r in M if r["study"] == "main" and r["corpus"] == c and r["det"] == d and "cut" in r)
        B.append(f"{CORP[c]} & {NAME[d]} & {cut:.1f} & " + " & ".join(f"{g(c, d, a, q):.1f}" for a in ("none", "none_cut", "common", "common_cut") for q in ("under", "over")) + " \\\\")
table("Effect of truncation handling", "cut", "llrrrrrrrrr",
      " & & & \\multicolumn{4}{c}{Threshold 0.5} & \\multicolumn{4}{c}{Fact-level calibration} \\\\\n\\cmidrule(lr){4-7}\\cmidrule(lr){8-11}\n & & & \\multicolumn{2}{c}{Scores only} & \\multicolumn{2}{c}{Runtime rule} & \\multicolumn{2}{c}{Scores only} & \\multicolumn{2}{c}{Runtime rule} \\\\\n\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-9}\\cmidrule(lr){10-11}\nCorpus & Encoder & Truncated & Under & Over & Under & Over & Under & Over & Under & Over \\\\", B,
      "Table~\\ref{tab:cut} uses the fine-tuned fact detectors of the main experiment on the reserved test sets. Under the runtime rule, a false label becomes unknown when the text exceeds 512 tokens. \\emph{Truncated} is the percentage of test texts above that limit. The other columns give each text group equal weight. The truncated Thai texts carried 16.0\\% of this weight for DistilBERT and 1.5\\% for mmBERT. Values are means over v1--v5 and five splits.")
