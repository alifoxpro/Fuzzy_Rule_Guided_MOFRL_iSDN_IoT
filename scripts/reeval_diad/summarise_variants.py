# -*- coding: utf-8 -*-
"""
Summarise the matched B4 controls written by run_variant.py
(assessment points G07, M06, M05/G08, G11).

For each ground-truth root (reeval_diad, reeval_cic) and each variant, reads
  <root>/seed_<s>/variants/<variant>/evaluation_test.json   (s in 42, 123, 2026)
and reports mean +/- sample sd over the three seeds of the pooled TEST metrics,
plus a two-sided paired t-test (pairs = seeds) of every variant against the
matched baseline 'rules', unadjusted and Holm-adjusted over all the other
variants (nine comparisons) per dataset and metric.

  python scripts/reeval_diad/summarise_variants.py
Writes experiments/variants_summary.json and experiments/variants_table.tex.
"""
import json
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "experiments"
SEEDS = [42, 123, 2026]
ALL_VARIANTS = ["rules", "nofuzzy", "shuffled", "random", "lookup", "noL9", "full", "link_only", "pbrs", "scalar"]
# a variant is summarised only when all seeds of both datasets have finished
VARIANTS = [v for v in ALL_VARIANTS
            if all((EXP / r / f"seed_{s}" / "variants" / v / "evaluation_test.json").exists()
                   for r in ("reeval_diad", "reeval_cic") for s in SEEDS)]
WORDS = {6: "six", 7: "seven", 8: "eight", 9: "nine"}
METRICS = ["macro_recall", "macro_f1", "balanced_acc_binary", "fpr_binary", "fnr_binary"]
DATASETS = {"reeval_diad": "DIAD2024 (capture-disjoint)", "reeval_cic": "CICIoT2023 (by part file)"}
LABEL = {"rules": "rules (matched B4)", "nofuzzy": "no rule bonus ($\\lambda=0$)",
         "shuffled": "shuffled consequents", "random": "random rules", "lookup": "crisp lookup (non-fuzzy)",
         "noL9": "rules mined without L9",
         "full": "rules + active $R_{\\text{link}}$", "link_only": "$R_{\\text{link}}$ only ($\\lambda=0$)",
         "pbrs": "PBRS instead of $R_{\\text{fuzzy}}$", "scalar": "scalar reward ($\\lambda=\\mu=0$)"}


def load(root, seed, variant):
    with open(EXP / root / f"seed_{seed}" / "variants" / variant / "evaluation_test.json", encoding="utf-8") as f:
        return json.load(f)["B4"]["pooled"]["dqn"]


def holm(pvals):
    """Holm step-down adjustment; returns adjusted p in the input order."""
    order = sorted(range(len(pvals)), key=lambda i: pvals[i])
    adj, run, n = [0.0] * len(pvals), 0.0, len(pvals)
    for r, i in enumerate(order):
        run = max(run, min(1.0, (n - r) * pvals[i]))
        adj[i] = run
    return adj


def summarise():
    out = {"seeds": SEEDS, "metrics": METRICS, "test": "two-sided paired t-test vs 'rules' over seeds", "datasets": {}}
    for root in DATASETS:
        x = {v: {m: np.array([load(root, s, v)[m] for s in SEEDS], dtype=float) for m in METRICS} for v in VARIANTS}
        d = {}
        for v in VARIANTS:
            d[v] = {}
            for m in METRICS:
                a = x[v][m]
                p = None if v == "rules" else float(stats.ttest_rel(x["rules"][m], a).pvalue)
                d[v][m] = {"per_seed": a.tolist(), "mean": float(a.mean()), "sd": float(a.std(ddof=1)), "p_vs_rules": p}
        others = [v for v in VARIANTS if v != "rules"]
        for m in METRICS:   # Holm over all comparisons per dataset and metric
            for v, q in zip(others, holm([d[v][m]["p_vs_rules"] for v in others])):
                d[v][m]["p_holm"] = q
        out["datasets"][root] = d
    return out


def min_holm(s):
    return min(d[v][m]["p_holm"] for d in s["datasets"].values() for v in d if v != "rules"
               for m in ("macro_recall", "balanced_acc_binary"))


def latex(s):
    cols = ["macro_recall", "balanced_acc_binary", "fpr_binary", "fnr_binary"]
    L = [r"\begin{table*}[!htbp]", r"\centering",
         r"\caption{Matched B4 controls on the ground-truth TEST splits. Every variant restarts from the same",
         r"B3 (FedProx) models of the seed and retrains phase B4 for the same number of rounds; only the B4",
         r"reward or rule base differs. Mean $\pm$ standard deviation over seeds $\{42, 123, 2026\}$; $p$:",
         r"two-sided paired $t$-test against the matched baseline (pairs $=$ seeds, $n=3$), unadjusted; after",
         f"Holm correction over the {WORDS.get(len(VARIANTS) - 1, len(VARIANTS) - 1)} comparisons per dataset and metric, no difference in macro-recall or BA is",
         f"significant (smallest adjusted $p = {min_holm(s):.2f}$). Source:",
         r"\texttt{experiments/variants\_summary.json} (\texttt{scripts/reeval\_diad/summarise\_variants.py}).}\label{tab:variants}",
         r"\scriptsize", r"\setlength{\tabcolsep}{2.5pt}", r"\begin{tabular}{@{}lcccccccccc@{}}", r"\toprule",
         r"& \multicolumn{5}{c}{\textbf{DIAD2024 (capture-disjoint)}} & \multicolumn{5}{c}{\textbf{CICIoT2023 (by part file)}} \\",
         r"\cmidrule(lr){2-6}\cmidrule(lr){7-11}",
         r"\textbf{B4 variant} & \textbf{Macro-recall} & $p$ & \textbf{BA} & \textbf{FPR} & \textbf{FNR}"
         r" & \textbf{Macro-recall} & $p$ & \textbf{BA} & \textbf{FPR} & \textbf{FNR} \\", r"\midrule"]
    for v in VARIANTS:
        cells = []
        for root in DATASETS:
            d = s["datasets"][root][v]
            mr = d["macro_recall"]
            cells.append(f"${mr['mean']:.3f}{{\\pm}}{mr['sd']:.3f}$")
            cells.append("---" if mr["p_vs_rules"] is None else f"${mr['p_vs_rules']:.2f}$")
            cells += [f"${d[m]['mean']:.3f}$" for m in cols[1:]]
        L.append(f"{LABEL[v]} & " + " & ".join(cells) + r" \\")
        if v == "rules":
            L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    return "\n".join(L) + "\n"


def main():
    s = summarise()
    (EXP / "variants_summary.json").write_text(json.dumps(s, indent=1), encoding="utf-8")
    (EXP / "variants_table.tex").write_text(latex(s), encoding="utf-8")
    for root, name in DATASETS.items():
        print(f"\n== {name}")
        print(f"  {'variant':10s} " + " ".join(f"{m[:12]:>22s}" for m in METRICS))
        for v in VARIANTS:
            d = s["datasets"][root][v]
            row = []
            for m in METRICS:
                p = d[m]["p_vs_rules"]
                row.append(f"{d[m]['mean']:.4f}±{d[m]['sd']:.4f}" + ("        " if p is None else f" p={p:.3f}"))
            print(f"  {v:10s} " + " ".join(f"{c:>22s}" for c in row))
    print("\nwrote experiments/variants_summary.json and experiments/variants_table.tex")


if __name__ == "__main__":
    main()
