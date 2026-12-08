"""Recompute every results table of the paper from the released result files.

    python scripts/reproduce/verify_paper_tables.py            # all tables
    python scripts/reproduce/verify_paper_tables.py --table phase_msr

Each table is rebuilt from the JSON files under experiments/ and compared, cell by
cell, with the value printed in the manuscript (rounded to the manuscript's
precision). The script needs only numpy and scipy; it does not retrain anything.
Exit status is 0 when every cell matches.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "experiments"
LINKS = ["Link_1_Core", "Link_2_Aggregation_L", "Link_3_Aggregation_R", "Link_4_Edge_L", "Link_5_Edge_R"]
SHORT = dict(zip(LINKS, ["L1-Core", "L2-AggrL", "L3-AggrR", "L4-EdgeL", "L5-EdgeR"]))
DS = {"ciciot2023": "CICIoT2023", "diad2024": "DIAD2024"}
N_EPISODES = 50  # evaluation episodes behind every per-run mean +/- std


def load(*parts):
    with open(EXP.joinpath(*parts), encoding="utf-8") as f:
        return json.load(f)


def phase(run, ds, ph):
    return load(run, ds, "results.json")[f"phase_{ph}"]


class Table:
    def __init__(self, name, title):
        self.name, self.title, self.rows, self.fail = name, title, [], 0

    def check(self, label, got, want, nd):
        ok = round(float(got), nd) == round(float(want), nd)
        self.fail += not ok
        self.rows.append(f"  {'ok ' if ok else 'XX '} {label:52s} computed {got:.{nd}f}   paper {want:.{nd}f}")

    def missing(self, label, want, why):
        self.fail += 1
        self.rows.append(f"  --  {label:52s} no result file ({why})   paper {want}")

    def report(self):
        status = "PASS" if self.fail == 0 else f"FAIL ({self.fail} cell(s))"
        print(f"\n== {self.name}: {self.title} -- {status}")
        print("\n".join(self.rows))
        return self.fail


def welch(m1, s1, m2, s2, n=N_EPISODES):
    t, p = stats.ttest_ind_from_stats(m1, s1, n, m2, s2, n, equal_var=False)
    d = (m1 - m2) / math.sqrt((s1 ** 2 + s2 ** 2) / 2)
    return t, p, d


def binary_from_severity(run, ds, sub):
    """Pooled binary counts. Attack = High/Medium severity rows; positive = RATE_LIMIT or BLOCK."""
    r = load(run, ds, sub, "results.json")
    tp = fp = fn = tn = 0
    for ln in LINKS:
        m = r[ln]["severity_action_matrix"]  # rows: severity High/Medium/Low, cols: ALLOW/RATE_LIMIT/BLOCK
        for i in range(3):
            for j in range(3):
                att, pos = i in (0, 1), j in (1, 2)
                c = m[i][j]
                tp += c * (att and pos); fn += c * (att and not pos)
                fp += c * (not att and pos); tn += c * (not att and not pos)
    acc = (tp + tn) / (tp + fp + fn + tn)
    prec, rec = tp / (tp + fp), tp / (tp + fn)
    f1 = 2 * prec * rec / (prec + rec)
    pn, rn = tn / (tn + fn), tn / (tn + fp)
    f1n = 2 * pn * rn / (pn + rn)
    mcc = (tp * tn - fp * fn) / math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return dict(acc=acc, prec=prec, rec=rec, f1=f1, macro_f1=(f1 + f1n) / 2, mcc=mcc)


# --------------------------------------------------------------------------- tables
def t_phase_msr():
    T = Table("phase_msr", "Phase-by-phase results, canonical run (experiments/results_StrategyB)")
    want = {
        ("ciciot2023", "b1"): (0.9985, 0.0018, 1.0000, 0.0004, 0.0000, 0.566),
        ("ciciot2023", "b2"): (0.9817, 0.0147, 0.9998, 0.0199, 0.0008, 0.556),
        ("ciciot2023", "b3"): (0.9978, 0.0028, 1.0000, 0.0036, 0.0053, 0.565),
        ("ciciot2023", "b4"): (0.9990, 0.0010, 1.0000, 0.0026, 0.0001, 0.554),
        ("diad2024", "b1"): (0.9996, 0.0004, 1.0000, 0.0001, 0.0000, 0.506),
        ("diad2024", "b2"): (0.9318, 0.0565, 0.9963, 0.2000, 0.0002, 0.470),
        ("diad2024", "b3"): (0.9028, 0.1036, 0.9870, 0.0018, 0.0212, 0.454),
        ("diad2024", "b4"): (0.8474, 0.1505, 0.9694, 0.0421, 0.0415, 0.414),
    }
    keys = ["mean_msr", "std_msr", "jain_fairness", "mean_fpr", "mean_fnr", "mean_reward"]
    for (ds, ph), w in want.items():
        p = phase("results_StrategyB", ds, ph)
        for k, v, nd in zip(keys, w, (4, 4, 4, 4, 4, 3)):
            T.check(f"{DS[ds]} {ph.upper()} {k}", p[k], v, nd)
    return T


def t_balanced():
    T = Table("balanced_metrics", "Binary detection metrics from the severity-action counts (canonical run)")
    want = {
        ("ciciot2023", "mosar_fedavg"): (0.9967, 0.9973, 0.9992, 0.9983, 0.9861, 0.9723),
        ("ciciot2023", "mosar_fedprox"): (0.9985, 0.9998, 0.9985, 0.9992, 0.9935, 0.9870),
        ("ciciot2023", "fuzzy_retrain"): (0.9998, 0.9998, 1.0000, 0.9999, 0.9991, 0.9982),
        ("diad2024", "mosar_fedavg"): (0.9512, 0.9433, 0.9998, 0.9707, 0.9128, 0.8389),
        ("diad2024", "mosar_fedprox"): (0.9554, 0.9515, 0.9957, 0.9731, 0.9217, 0.8513),
        ("diad2024", "fuzzy_retrain"): (0.8539, 0.8999, 0.9217, 0.9107, 0.7552, 0.5119),
    }
    for (ds, sub), w in want.items():
        m = binary_from_severity("results_StrategyB", ds, sub)
        for k, v in zip(["acc", "prec", "rec", "f1", "macro_f1", "mcc"], w):
            T.check(f"{DS[ds]} {sub} {k}", m[k], v, 4)
    return T


def t_phase_b0():
    T = Table("phase_b0", "Phase-B0 rule extraction (results.json -> phase_b0)")
    want = {
        "ciciot2023": [(4, 3, 1, 0, 0.972), (9, 1, 0, 8, 0.794), (8, 1, 3, 4, 0.761), (9, 0, 0, 9, 1.000), (8, 1, 2, 5, 0.779)],
        "diad2024": [(6, 5, 1, 0, 0.999), (6, 5, 1, 0, 1.000), (7, 6, 1, 0, 1.000), (6, 5, 1, 0, 0.999), (6, 5, 1, 0, 1.000)],
    }
    for ds, rows in want.items():
        b0 = load("results_StrategyB", ds, "results.json")["phase_b0"]
        for ln, w in zip(LINKS, rows):
            g = b0[ln]
            for k, v, nd in zip(["total_rules", "block_rules", "limit_rules", "allow_rules", "avg_confidence"], w, (0, 0, 0, 0, 3)):
                T.check(f"{DS[ds]} {SHORT[ln]} {k}", g[k], v, nd)
    return T


def t_stats():
    T = Table("stats", "Episode-level Welch t-tests, B4 vs B2/B3 (n = 50 per phase)")
    want = {
        ("ciciot2023", "b2"): (8.35, 5.1e-11, 1.67, 14.6), ("ciciot2023", "b3"): (2.94, 4.7e-3, 0.59, 2.8),
        ("diad2024", "b2"): (-3.71, 4.4e-4, -0.74, 0.38), ("diad2024", "b3"): (-2.14, 3.5e-2, -0.43, 0.69),
    }
    for (ds, other), (wt, wp, wd, wr) in want.items():
        b4, o = phase("results_StrategyB", ds, "b4"), phase("results_StrategyB", ds, other)
        t, p, d = welch(b4["mean_msr"], b4["std_msr"], o["mean_msr"], o["std_msr"])
        lab = f"{DS[ds]} B4 vs {other.upper()}"
        T.check(lab + " t", t, wt, 2)
        T.check(lab + " p (2 significant digits)", float(f"{p:.1e}"), wp, 12)
        T.check(lab + " Cohen d", d, wd, 2)
        ratio = o["std_msr"] / b4["std_msr"]
        T.check(lab + " sigma ratio", ratio, wr, 1 if wr >= 1 else 2)
    return T


B4_KEYS = ["mean_msr", "jain_fairness", "mean_fpr", "mean_reward"]


def t_lambda():
    T = Table("lambda_ablation", "Lambda ablation on CICIoT2023, phase B4")
    rows = {"0.00": ("results_StrategyB_lam0.00", (0.9969, 0.0046, 1.0000, 0.0058, 0.565)),
            "0.10": ("results_StrategyB_lam0.10", (0.9869, 0.0238, 0.9994, 0.0049, 0.553)),
            "0.25": ("results_StrategyB_mini_lam0.25", (0.9995, 0.0008, 1.0000, 0.0143, 0.573)),
            "0.50": ("results_StrategyB_lam0.50", (0.9993, 0.0011, 1.0000, 0.0019, 0.542))}
    for lam, (run, w) in rows.items():
        p = phase(run, "ciciot2023", "b4")
        for k, v, nd in zip(["mean_msr", "std_msr", "jain_fairness", "mean_fpr", "mean_reward"], w, (4, 4, 4, 4, 3)):
            T.check(f"lambda={lam} {k} [{run}]", p[k], v, nd)
    return T


def t_lambda_mu():
    T = Table("lambda_mu_sweep", "(lambda, mu) sweep, phase B4")
    rows = [  # (lambda, mu), CICIoT2023 run, paper CIC, DIAD2024 run, paper DIAD
        ("0.10,0.10", "results_StrategyB_lam0.10", (0.9869, 0.9994, 0.0049, 0.553), "results_StrategyB_lam0.10_mu0.10_diad", (0.9948, 1.0000, 0.0000, 0.525)),
        ("0.25,0.10", "results_StrategyB", (0.9990, 1.0000, 0.0026, 0.554), "results_StrategyB", (0.8474, 0.9694, 0.0421, 0.414)),
        ("0.50,0.10", "results_StrategyB_lam0.50", (0.9993, 1.0000, 0.0019, 0.542), "results_StrategyB_lam0.50_mu0.10_diad", (0.9964, 1.0000, 0.0080, 0.572)),
        ("0.25,0.05", "results_StrategyB_lam0.25_mu0.05", (0.9397, 0.9843, 0.0045, 0.549), "results_StrategyB_lam0.25_mu0.05_diad", (0.9976, 1.0000, 0.0000, 0.545)),
        ("0.25,0.20", "results_StrategyB_lam0.25_mu0.20", (0.9397, 0.9843, 0.0045, 0.549), "results_StrategyB_lam0.25_mu0.20_diad", (0.9959, 1.0000, 0.0480, 0.543)),
        ("0.10,0.20", "results_StrategyB_lam0.10_mu0.20", (0.9988, 1.0000, 0.0000, 0.578), "results_StrategyB_lam0.10_mu0.20_diad", (0.9989, 1.0000, 0.0080, 0.527)),
    ]
    for lm, rc, wc, rd, wd in rows:
        for ds, run, w in (("ciciot2023", rc, wc), ("diad2024", rd, wd)):
            p = phase(run, ds, "b4")
            for k, v, nd in zip(B4_KEYS, w, (4, 4, 4, 3)):
                T.check(f"({lm}) {DS[ds]} {k} [{run}]", p[k], v, nd)
    return T


def _topsis_report(ds):
    """D+/D- are written only to the text report; CC and rank are in the JSON."""
    rows, on = {}, False
    for line in (EXP / "results" / "fuzzy_topsis" / ds / "fuzzy_topsis_report.txt").read_text(encoding="utf-8").splitlines():
        if line.startswith("Model") and "D+" in line:
            on = True
            continue
        if on:
            parts = line.split()
            if len(parts) != 5:
                break
            rows[parts[0]] = tuple(float(x) for x in parts[1:4]) + (int(parts[4]),)
    return rows


def t_topsis():
    T = Table("topsis_cc", "Fuzzy-TOPSIS backbone audit (results/fuzzy_topsis/, regenerated by analysis/fuzzy_topsis_selection.py)")
    want = {
        "ciciot2023": {"Mamba-Only": (0.6432, 1.1887, 0.6489, 1), "CNN-Transformer": (1.1855, 0.6463, 0.3528, 2), "LSTM-Only": (1.2488, 0.5944, 0.3225, 3)},
        "diad2024": {"LSTM-Only": (0.0803, 0.6257, 0.8863, 1), "CNN-Transformer": (0.1984, 0.5085, 0.7194, 2), "Mamba-Only": (0.6463, 0.0597, 0.0846, 3)},
    }
    for ds, rows in want.items():
        rep = _topsis_report(ds)
        js = load("results", "fuzzy_topsis", ds, "fuzzy_topsis_results.json")
        for model, (dp, dm, cc, rank) in rows.items():
            T.check(f"{DS[ds]} {model} D+", rep[model][0], dp, 4)
            T.check(f"{DS[ds]} {model} D-", rep[model][1], dm, 4)
            T.check(f"{DS[ds]} {model} CC", js["closeness_coefficients"][model], cc, 4)
            T.check(f"{DS[ds]} {model} rank", js["ranking"].index(model) + 1, rank, 0)
    return T


def _rules(ds, ln):
    return load("results_StrategyB", ds, "afras_fl", ln, "phase5_rules.json")


def t_rules():
    T = Table("rule_stats / rule_stability / rule_dqn_agreement", "Rule-base statistics (phase5_rules.json + fuzzy_retrain/results.json)")
    want_stats = {
        "ciciot2023": [(6, 0.941, 49796, "4/2/0"), (11, 0.800, 16386, "1/1/9"), (10, 0.749, 9846, "1/4/5"), (11, 0.919, 10557, "1/1/9"), (11, 0.748, 10871, "1/3/7")],
        "diad2024": [(9, 0.937, 19467, "6/2/1"), (9, 0.926, 16508, "6/2/1"), (10, 0.974, 24394, "7/2/1"), (8, 0.913, 8979, "5/2/1"), (9, 0.950, 13677, "6/2/1")],
    }
    want_agree = {
        "ciciot2023": [(1.000, 0.667, 0.333), (0.982, 0.091, 0.891), (0.706, 0.100, 0.606), (0.255, 0.091, 0.164), (0.965, 0.091, 0.875)],
        "diad2024": [(0.494, 0.667, 0.173), (0.544, 0.667, 0.123), (0.142, 0.700, 0.558), (0.114, 0.625, 0.511), (0.278, 0.667, 0.388)],
    }
    want_stab = {"ciciot2023": (11, 9, 13, 5, 11), "diad2024": (6, 6, 7, 3, 6)}
    for ds in DS:
        b4 = load("results_StrategyB", ds, "fuzzy_retrain", "results.json")
        ante = {}
        for ln, ws, wa in zip(LINKS, want_stats[ds], want_agree[ds]):
            rules = _rules(ds, ln)
            acts = [r["consequent"] for r in rules]
            bla = f'{acts.count("BLOCK")}/{acts.count("RATE_LIMIT")}/{acts.count("ALLOW")}'
            lab = f"{DS[ds]} {SHORT[ln]}"
            T.check(lab + " #rules", len(rules), ws[0], 0)
            T.check(lab + " avg conf", np.mean([r["confidence"] for r in rules]), ws[1], 3)
            T.check(lab + " avg supp", np.mean([r["support"] for r in rules]), ws[2], 0)
            T.fail += bla != ws[3]
            T.rows.append(f"  {'ok ' if bla == ws[3] else 'XX '} {lab + ' B/L/A':52s} computed {bla}   paper {ws[3]}")
            ad = b4[ln]["action_distribution"]
            dqn_b = ad.get("BLOCK", 0) / sum(ad.values())
            rule_b = acts.count("BLOCK") / len(rules)
            T.check(lab + " DQN BLOCK frac", dqn_b, wa[0], 3)
            T.check(lab + " rule BLOCK frac", rule_b, wa[1], 3)
            T.check(lab + " |delta|", abs(dqn_b - rule_b), wa[2], 3)
            for r in rules:
                ante.setdefault(tuple(sorted((a[0], a[1]) for a in r["antecedents"])), []).append(r["consequent"])
        s2 = sum(len(v) >= 2 for v in ante.values()); s3 = sum(len(v) >= 3 for v in ante.values())
        same = sum(len(v) >= 2 and len(set(v)) == 1 for v in ante.values())
        w = want_stab[ds]
        for lab, g, v in [("shared>=2", s2, w[0]), ("shared>=3", s3, w[1]), ("unique antecedents", len(ante), w[2]),
                          ("consistent consequents", same, w[3]), ("shared antecedents (denominator)", s2, w[4])]:
            T.check(f"{DS[ds]} {lab}", g, v, 0)
    return T


def t_strategy_ab():
    T = Table("strategy_ab / strategy_ab_stats", "Strategy A (results_StrategyA) vs Strategy B (results_StrategyB)")
    pairs = [("a", "b1", "Indep."), ("b", "b2", "FedAvg"), ("c", "b3", "FedProx")]
    want = {
        "ciciot2023": [(0.8903, 0.1120, 0.9985, 0.0018), (0.6511, 0.2039, 0.9817, 0.0147), (0.8227, 0.1357, 0.9978, 0.0028)],
        "diad2024": [(0.9758, 0.0080, 0.9996, 0.0004), (0.8431, 0.1401, 0.9318, 0.0565), (0.9361, 0.0378, 0.9028, 0.1036)],
    }
    want_fpr = {"ciciot2023": (0.0750, 0.0036), "diad2024": (0.2698, 0.0018)}
    want_t = {("ciciot2023", "FedAvg"): (11.43, 1.8e-15, 2.29), ("ciciot2023", "FedProx"): (9.19, 3.1e-12, 1.84),
              ("diad2024", "FedAvg"): (4.15, 9.8e-5, 0.83), ("diad2024", "FedProx"): (-4.04, 1.7e-4, -0.81)}
    for ds in DS:
        A = load("results_StrategyA", ds, "results.json")
        for (pa, pb, lab), w in zip(pairs, want[ds]):
            a, b = A[f"phase_{pa}"], phase("results_StrategyB", ds, pb)
            T.check(f"{DS[ds]} {lab} A MSR", a["mean_msr"], w[0], 4); T.check(f"{DS[ds]} {lab} A std", a["std_msr"], w[1], 4)
            T.check(f"{DS[ds]} {lab} B MSR", b["mean_msr"], w[2], 4); T.check(f"{DS[ds]} {lab} B std", b["std_msr"], w[3], 4)
        T.check(f"{DS[ds]} FedProx FPR A", A["phase_c"]["mean_fpr"], want_fpr[ds][0], 4)
        T.check(f"{DS[ds]} FedProx FPR B", phase("results_StrategyB", ds, "b3")["mean_fpr"], want_fpr[ds][1], 4)
        for lab, (pa, pb) in [("FedAvg", ("b", "b2")), ("FedProx", ("c", "b4"))]:
            a, b = A[f"phase_{pa}"], phase("results_StrategyB", ds, pb)
            t, p, d = welch(b["mean_msr"], b["std_msr"], a["mean_msr"], a["std_msr"])
            wt, wp, wd = want_t[(ds, lab)]
            T.check(f"{DS[ds]} A-{lab} vs B-{pb.upper()} t", t, wt, 2)
            T.check(f"{DS[ds]} A-{lab} vs B-{pb.upper()} p", float(f"{p:.1e}"), wp, 12)
            T.check(f"{DS[ds]} A-{lab} vs B-{pb.upper()} Cohen d", d, wd, 2)
    return T


def t_multiseed():
    T = Table("multiseed", "Five-seed mean-of-run MSR (seeds 42, 123, 2026, 7, 314)")
    runs = {"ciciot2023": ["results_StrategyB", "results_StrategyB_s123", "results_StrategyB_s2026", "results_StrategyB_seed_7", "results_StrategyB_seed_314"],
            "diad2024": ["results_StrategyB", "results_StrategyB_s123", "results_StrategyB_seed_2026", "results_StrategyB_seed_7", "results_StrategyB_seed_314"]}
    want = {("ciciot2023", "b2"): (0.9389, 0.0477, 0.8798, 0.9981), ("ciciot2023", "b3"): (0.9835, 0.0206, 0.9579, 1.0090),
            ("ciciot2023", "b4"): (0.9847, 0.0234, 0.9557, 1.0138), ("diad2024", "b2"): (0.8904, 0.1216, 0.7395, 1.0414),
            ("diad2024", "b3"): (0.9591, 0.0408, 0.9085, 1.0098), ("diad2024", "b4"): (0.9604, 0.0645, 0.8803, 1.0404)}
    boot = {("ciciot2023", "b2"): (0.9029, 0.9748), ("ciciot2023", "b3"): (0.9650, 0.9971), ("ciciot2023", "b4"): (0.9637, 0.9968),
            ("diad2024", "b2"): (0.7787, 0.9618), ("diad2024", "b3"): (0.9249, 0.9892), ("diad2024", "b4"): (0.9011, 0.9963)}
    tq = stats.t.ppf(0.975, 4)
    for (ds, ph), w in want.items():
        x = np.array([phase(r, ds, ph)["mean_msr"] for r in runs[ds]])
        m, s = x.mean(), x.std(ddof=1)
        h = tq * s / math.sqrt(len(x))
        for lab, g, v in zip(["mean", "std", "CI low", "CI high"], [m, s, m - h, m + h], w):
            T.check(f"{DS[ds]} {ph.upper()} {lab}", g, v, 4)
        # bounded percentile bootstrap of the mean (10,000 resamples, generator seed 0)
        bm = np.random.default_rng(0).choice(x, (10000, len(x)), replace=True).mean(1)
        for lab, g, v in zip(["bootstrap low", "bootstrap high"], np.percentile(bm, [2.5, 97.5]), boot[(ds, ph)]):
            T.check(f"{DS[ds]} {ph.upper()} {lab}", g, v, 4)
    return T


def t_ablation():
    T = Table("ablation_6cell", "Per-component ablation cells")
    cells = {
        "(a) scalar reward": ("results_StrategyB_cell_a_scalar", {"ciciot2023": (0.9982, 0.9894, 0.0000), "diad2024": (0.9996, 0.9987, 0.0000)}),
        "(b) MOSAR only": ("results_StrategyB_cell_b_mosar_only", {"ciciot2023": (0.9909, 0.9994, 0.0000), "diad2024": (0.9989, 0.9978, 0.0000)}),
        "(d) MOSAR + AFRAS-FL (mu=0)": ("results_StrategyB_cell_d_mosar_afras", {"ciciot2023": (0.9909, 0.9397, 0.0045), "diad2024": (0.9989, 0.9959, 0.0480)}),
        "(e) complete R_total": ("results_StrategyB", {"ciciot2023": (0.9978, 0.9990, 0.0026), "diad2024": (0.9028, 0.8474, 0.0421)}),
        "(f) MOSAR + PBRS": ("results_StrategyB_pbrs", {"ciciot2023": (0.9334, 0.9930, 0.0640), "diad2024": (0.9959, 0.9956, 0.0000)}),
    }
    for lab, (run, rows) in cells.items():
        for ds, (b3, b4, fpr) in rows.items():
            T.check(f"{lab} {DS[ds]} B3 MSR", phase(run, ds, "b3")["mean_msr"], b3, 4)
            T.check(f"{lab} {DS[ds]} B4 MSR", phase(run, ds, "b4")["mean_msr"], b4, 4)
            T.check(f"{lab} {DS[ds]} B4 FPR", phase(run, ds, "b4")["mean_fpr"], fpr, 4)
    return T


def _rls_phases(ds):
    """Record-level TEST evaluation written by training/evaluate_on_test_legacy.py (50 episodes).
    A re-evaluation of the saved models, if present, is used only for phases the original file lacks."""
    base = EXP / "results_StrategyB_rls" / ds
    orig = load("results_StrategyB_rls", ds, "evaluation_on_test.json")["phases"]
    src = {k: "evaluation_on_test.json" for k in orig}
    re_file = base / "evaluation_on_test_reevaluated.json"
    if re_file.exists():
        for k, v in json.load(open(re_file, encoding="utf-8"))["phases"].items():
            if k not in orig:
                orig[k], src[k] = v, re_file.name
    return orig, src


def t_rls():
    T = Table("rls_test / rls_balanced / rls_l9_mitigation", "Record-level TEST split (results_StrategyB_rls)")
    paper = {
        "diad2024": {"B2_FedAvg": (0.7928, 0.9445, 0.066, 0.000, 0.934, 0.967), "B3_FedProx": (0.9103, 0.9915, 0.066, 0.000, 0.934, 0.967),
                     "B4_Fuzzy": (0.9038, 0.9837, 0.046, 0.000, 0.954, 0.977)},
        "ciciot2023": {"B2_FedAvg": (0.8643, 0.9731, 0.800, 0.000, 0.200, 0.600), "B3_FedProx": (0.6286, 0.7908, 0.449, 0.000, 0.551, 0.775)},
    }  # MSR, JFI, FPR, FNR (tab:rls_test); specificity, balanced acc. (tab:rls_balanced)
    for ds, rows in paper.items():
        ph, src = _rls_phases(ds)
        for name, (msr, jfi, fpr, fnr, spec, bacc) in rows.items():
            lab = f"{DS[ds]} {name}"
            if name not in ph:
                T.missing(lab + " MSR/JFI/FPR/FNR", f"{msr}/{jfi}/{fpr}/{fnr}", "overwritten by the B4-only L9 re-run on 2026-08-29")
                continue
            p = ph[name]
            T.check(f"{lab} MSR [{src[name]}]", p["msr_mean_of_links"], msr, 4)
            T.check(f"{lab} JFI [{src[name]}]", p["jfi"], jfi, 4)
            T.check(f"{lab} FPR [{src[name]}]", p["fpr_mean_of_links"], fpr, 3)
            T.check(f"{lab} FNR [{src[name]}]", p["fnr_mean_of_links"], fnr, 3)
            T.check(f"{lab} specificity", 1 - p["fpr_mean_of_links"], spec, 3)
            T.check(f"{lab} balanced acc.", 1 - (p["fpr_mean_of_links"] + p["fnr_mean_of_links"]) / 2, bacc, 3)
    # CICIoT2023 B4: the paper reports the original (pre-mitigation) run and the L9-mitigated run.
    # Pre-mitigation B4: retrained without the L9 rule-diversity step from the same B1-B3
    # checkpoints (AFRAS_L9_DIVERSITY=0, --suffix _rls_noL9_eps), evaluated with the same evaluator.
    o = load("results_StrategyB_rls_noL9_eps", "ciciot2023", "evaluation_on_test.json")["phases"]["B4_Fuzzy"]
    T.check("CICIoT2023 B4 original MSR", o["msr_mean_of_links"], 0.5757, 4)
    T.check("CICIoT2023 B4 original JFI", o["jfi"], 0.7336, 4)
    T.check("CICIoT2023 B4 original FPR", o["fpr_mean_of_links"], 0.689, 3)
    T.check("CICIoT2023 B4 original FNR", o["fnr_mean_of_links"], 0.000, 3)
    T.check("CICIoT2023 B4 original specificity", 1 - o["fpr_mean_of_links"], 0.311, 3)
    T.check("CICIoT2023 B4 original balanced acc.", 1 - (o["fpr_mean_of_links"] + o["fnr_mean_of_links"]) / 2, 0.656, 3)
    ph, src = _rls_phases("ciciot2023")
    p = ph["B4_Fuzzy"]
    T.check("CICIoT2023 B4 L9 delta MSR (pp)", 100 * (p["msr_mean_of_links"] - o["msr_mean_of_links"]), 10.29, 2)
    T.check("CICIoT2023 B4 L9 delta FPR (pp)", 100 * (p["fpr_mean_of_links"] - o["fpr_mean_of_links"]), -40.92, 2)
    T.check("CICIoT2023 B4 L9 delta JFI (pp)", 100 * (p["jfi"] - o["jfi"]), 8.09, 2)
    T.check("CICIoT2023 B4 L9-mitigated MSR", p["msr_mean_of_links"], 0.6786, 4)
    T.check("CICIoT2023 B4 L9-mitigated FPR", p["fpr_mean_of_links"], 0.280, 3)
    T.check("CICIoT2023 B4 L9-mitigated JFI", p["jfi"], 0.8145, 4)
    T.check("CICIoT2023 B4 L9-mitigated specificity", 1 - p["fpr_mean_of_links"], 0.720, 3)
    T.check("CICIoT2023 B4 L9-mitigated balanced acc.", 1 - (p["fpr_mean_of_links"] + p["fnr_mean_of_links"]) / 2, 0.860, 3)
    return T


def t_text():
    T = Table("text", "Derived numbers quoted in the running text")
    S = "results_StrategyB"
    c = {k: phase(S, "ciciot2023", k) for k in ("b1", "b2", "b3", "b4")}
    d = {k: phase(S, "diad2024", k) for k in ("b1", "b2", "b3", "b4")}
    A = {ds: load("results_StrategyA", ds, "results.json") for ds in DS}
    T.check("DIAD PBRS minus canonical B4 MSR (pp)", 100 * (phase("results_StrategyB_pbrs", "diad2024", "b4")["mean_msr"] - d["b4"]["mean_msr"]), 14.8, 1)
    T.check("CIC B1 FPR (x1e-4)", 1e4 * c["b1"]["mean_fpr"], 4.5, 1)
    T.check("CIC B4 FPR (x1e-3)", 1e3 * c["b4"]["mean_fpr"], 2.6, 1)
    mcc = {s: binary_from_severity(S, "diad2024", s)["mcc"] for s in ("mosar_fedprox", "fuzzy_retrain")}
    T.check("DIAD MCC gap B3-B4", mcc["mosar_fedprox"] - mcc["fuzzy_retrain"], 0.34, 2)
    lam = [phase(r, "ciciot2023", "b4")["mean_msr"] for r in ("results_StrategyB_lam0.00", "results_StrategyB_lam0.10",
                                                              "results_StrategyB_mini_lam0.25", "results_StrategyB_lam0.50")]
    T.check("CIC lambda MSR span (pp)", 100 * (max(lam) - min(lam)), 1.26, 2)
    T.check("CIC FedProx FPR ratio A/B", A["ciciot2023"]["phase_c"]["mean_fpr"] / c["b3"]["mean_fpr"], 20.6, 1)
    T.check("DIAD FedProx FPR ratio A/B", A["diad2024"]["phase_c"]["mean_fpr"] / d["b3"]["mean_fpr"], 150.2, 1)
    T.check("DIAD Strategy A FedAvg FPR", A["diad2024"]["phase_b"]["mean_fpr"], 0.1175, 4)
    wins = 0
    for ds in DS:
        for pa, pb in (("a", "b1"), ("b", "b2"), ("c", "b3")):
            a, b = A[ds][f"phase_{pa}"], phase(S, ds, pb)
            wins += (b["mean_msr"] > a["mean_msr"]) + (b["jain_fairness"] > a["jain_fairness"]) \
                + (b["mean_fpr"] < a["mean_fpr"]) + (b["mean_reward"] > a["mean_reward"])
    T.check("Strategy B wins over A (of 24)", wins, 21, 0)
    runs = {"ciciot2023": ["results_StrategyB", "results_StrategyB_s123", "results_StrategyB_s2026", "results_StrategyB_seed_7", "results_StrategyB_seed_314"],
            "diad2024": ["results_StrategyB", "results_StrategyB_s123", "results_StrategyB_seed_2026", "results_StrategyB_seed_7", "results_StrategyB_seed_314"]}
    x = {ds: {k: np.array([phase(r, ds, k)["mean_msr"] for r in rr]) for k in ("b2", "b3", "b4")} for ds, rr in runs.items()}
    for ds, (t3, p3, w, pw, t2, p2) in {"ciciot2023": (0.093, 0.928, 6, 0.812, 1.930, 0.103),
                                       "diad2024": (0.037, 0.972, 5, 0.625, 1.136, 0.299)}.items():
        r = stats.ttest_ind(x[ds]["b4"], x[ds]["b3"], equal_var=False)
        T.check(f"{DS[ds]} run-level Welch t B4 vs B3", r.statistic, t3, 3); T.check(f"{DS[ds]} run-level Welch p B4 vs B3", r.pvalue, p3, 3)
        r = stats.wilcoxon(x[ds]["b4"], x[ds]["b3"])
        T.check(f"{DS[ds]} Wilcoxon W B4 vs B3", r.statistic, w, 0); T.check(f"{DS[ds]} Wilcoxon p B4 vs B3", r.pvalue, pw, 3)
        r = stats.ttest_ind(x[ds]["b4"], x[ds]["b2"], equal_var=False)
        T.check(f"{DS[ds]} run-level Welch t B4 vs B2", r.statistic, t2, 3); T.check(f"{DS[ds]} run-level Welch p B4 vs B2", r.pvalue, p2, 3)
    T.check("DIAD B4 run-level sigma (pp)", 100 * x["diad2024"]["b4"].std(ddof=1), 6.4, 1)
    pb = binary_from_severity("results_StrategyB_pbrs", "diad2024", "fuzzy_retrain")
    T.check("DIAD PBRS Macro-F1", pb["macro_f1"], 0.878, 3); T.check("DIAD PBRS MCC", pb["mcc"], 0.780, 3)
    dd = load("results_StrategyB_rls", "diad2024", "evaluation_on_test.json")["phases"]
    ba = [1 - (q["fpr_mean_of_links"] + q["fnr_mean_of_links"]) / 2 for q in dd.values()]
    T.check("DIAD record-level BA min", min(ba), 0.967, 3); T.check("DIAD record-level BA max", max(ba), 0.977, 3)
    cic = load("results_StrategyB_rls", "ciciot2023", "evaluation_on_test_reevaluated.json")["phases"]
    o = load("results_StrategyB_rls_noL9_eps", "ciciot2023", "evaluation_on_test.json")["phases"]["B4_Fuzzy"]
    allm = [q["msr_mean_of_links"] for q in list(dd.values()) + list(cic.values())] + [o["msr_mean_of_links"]]
    T.check("min record-level MSR, federated phases", math.floor(100 * min(allm)) / 100, 0.57, 2)
    T.check("DIAD B3 test-over-train MSR gap (pp)", 100 * (dd["B3_FedProx"]["msr_mean_of_links"] - d["b3"]["mean_msr"]), 0.75, 2)
    # cell (d) = active rule bonus vs cell (b) = MOSAR only, and PBRS vs canonical
    for ds, want in (("ciciot2023", 6.0), ("diad2024", 0.2)):
        cb = phase("results_StrategyB_cell_b_mosar_only", ds, "b4")["mean_msr"]
        cd = phase("results_StrategyB_cell_d_mosar_afras", ds, "b4")["mean_msr"]
        T.check(f"{DS[ds]} B4 MSR cell (b) - cell (d) (pp)", 100 * (cb - cd), want, 1)
    T.check("CIC canonical B4 minus PBRS B4 MSR (pp)",
            100 * (c["b4"]["mean_msr"] - phase("results_StrategyB_pbrs", "ciciot2023", "b4")["mean_msr"]), 0.6, 1)
    return T


def fuzzy_active(run, ds):
    """'active' if the logged mean R_fuzzy differs from the no-rule value -0.05 in every FL round."""
    def find(o, acc):
        if isinstance(o, dict):
            for k, v in o.items():
                if k == "fuzzy_reward_avg":
                    acc.append(v)
                else:
                    find(v, acc)
        elif isinstance(o, list):
            for v in o:
                find(v, acc)
    acc = []
    find(load(run, ds, "fuzzy_retrain", "results.json"), acc)
    vals = [x for a in acc for x in (a if isinstance(a, list) else [a]) if isinstance(x, (int, float))]
    act = [abs(x + 0.05) > 1e-6 for x in vals]
    return "active" if act and all(act) else ("inactive" if not any(act) else "mixed")


def t_fuzzy_activity():
    T = Table("fuzzy_activity", "Rule bonus active / inactive per run (tab:fuzzy_activity)")
    B = "results_StrategyB"
    want = {(B, "ciciot2023"): "inactive", (B, "diad2024"): "inactive",
            (B + "_s123", "ciciot2023"): "inactive", (B + "_s123", "diad2024"): "inactive",
            (B + "_s2026", "ciciot2023"): "inactive", (B + "_seed_2026", "diad2024"): "active",
            (B + "_seed_7", "ciciot2023"): "active", (B + "_seed_7", "diad2024"): "active",
            (B + "_seed_314", "ciciot2023"): "active", (B + "_seed_314", "diad2024"): "active",
            (B + "_lam0.00", "ciciot2023"): "inactive", (B + "_lam0.10", "ciciot2023"): "inactive",
            (B + "_lam0.50", "ciciot2023"): "inactive",
            (B + "_lam0.10_mu0.10_diad", "diad2024"): "active", (B + "_lam0.50_mu0.10_diad", "diad2024"): "active",
            (B + "_lam0.25_mu0.05", "ciciot2023"): "active", (B + "_lam0.25_mu0.20", "ciciot2023"): "active",
            (B + "_lam0.10_mu0.20", "ciciot2023"): "active",
            (B + "_lam0.25_mu0.05_diad", "diad2024"): "active", (B + "_lam0.25_mu0.20_diad", "diad2024"): "active",
            (B + "_lam0.10_mu0.20_diad", "diad2024"): "active",
            (B + "_cell_d_mosar_afras", "ciciot2023"): "active", (B + "_cell_d_mosar_afras", "diad2024"): "active",
            (B + "_pbrs", "ciciot2023"): "active", (B + "_pbrs", "diad2024"): "active",
            (B + "_rls", "ciciot2023"): "active", (B + "_rls", "diad2024"): "active",
            (B + "_rls_noL9_eps", "ciciot2023"): "active"}
    for (run, ds), w in want.items():
        got = fuzzy_active(run, ds)
        T.check(f"{run}/{ds} {w} (got {got})", float(got == w), 1.0, 0)
    return T


def t_partition():
    T = Table("role_partition", "Realised five-link partition (tab:role_partition)")
    paper = {"ciciot2023": [(6314492, 73.1, 24.8, 2.1), (5001761, 73.8, 20.9, 5.3), (4252343, 21.7, 73.6, 4.7),
                            (1773077, 26.0, 44.2, 29.8), (3742368, 49.3, 41.8, 8.8)],
             "diad2024": [(2699192, 54.2, 43.0, 2.8), (2096114, 55.8, 36.9, 7.3), (2728855, 10.7, 85.1, 4.2),
                          (1032464, 14.2, 56.2, 29.6), (1934826, 30.2, 60.0, 9.8)]}
    total = {"ciciot2023": 21084041, "diad2024": 10491451}
    for ds, rows in paper.items():
        rep_ = load("partition", f"{ds}_distribution_report.json")["links"]
        for link, (n, h, m, lo) in zip(LINKS, rows):
            r = rep_[link]
            T.check(f"{DS[ds]} {SHORT[link]} records", r["total"], n, 0)
            for cls, w in (("High", h), ("Medium", m), ("Low", lo)):
                T.check(f"{DS[ds]} {SHORT[link]} {cls} %", 100 * r["counts"][cls] / r["total"], w, 1)
        T.check(f"{DS[ds]} total records", sum(rep_[l]["total"] for l in LINKS), total[ds], 0)
    return T


def t_gt_diad():
    T = Table("gt_diad", "Ground-truth capture-disjoint DIAD2024 re-evaluation (tab:gt_diad, tab:gt_diad_links, text)")
    g = load("reeval_diad", "paper_tables_gt.json")
    paper = {"B1_Independent": (0.677, 0.031, 0.696, 0.037, 0.670, 0.037, 0.800, 0.006, 0.362, 0.006, 0.039, 0.007, 0.886, 0.034),
             "B2_FedAvg":      (0.573, 0.043, 0.607, 0.036, 0.571, 0.042, 0.713, 0.059, 0.549, 0.116, 0.024, 0.005, 0.744, 0.070),
             "B3_FedProx":     (0.646, 0.029, 0.670, 0.032, 0.641, 0.032, 0.778, 0.003, 0.412, 0.008, 0.031, 0.005, 0.857, 0.024),
             "B4_Fuzzy":       (0.690, 0.020, 0.712, 0.022, 0.688, 0.024, 0.795, 0.004, 0.368, 0.018, 0.042, 0.009, 0.904, 0.019)}
    cols = ["msr_gt", "macro_recall", "macro_f1", "balanced_acc_binary", "fpr_binary", "fnr_binary", "agreement_with_detector"]
    for p_, vals in paper.items():
        for j, m in enumerate(cols):
            T.check(f"{p_} {m} mean", g["pooled"][p_][m][0], vals[2 * j], 3)
            T.check(f"{p_} {m} sd", g["pooled"][p_][m][1], vals[2 * j + 1], 3)
    for m, w in zip(cols[:-1], (0.701, 0.729, 0.708, 0.780, 0.388, 0.053)):
        T.check(f"Detector_only {m}", g["pooled"]["Detector_only"][m][0], w, 3)
    links = [((957, 541, 409), 0.973, 0.036, 0.074, 0.926, 0.035, 0.861, 0.087),
             ((765, 362, 818), 0.994, 0.557, 0.041, 0.959, 0.022, 0.939, 0.035),
             ((192, 1084, 613), 0.622, 0.959, 0.406, 0.594, 0.027, 0.525, 0.012),
             ((96, 271, 1637), 0.729, 0.018, 0.943, 0.057, 0.088, 0.170, 0.041),
             ((383, 542, 1023), 0.786, 0.731, 0.964, 0.036, 0.078, 0.023, 0.082)]
    for k, (cc, rh, rm, rl, fp, fn, dfp, dfn) in enumerate(links):
        e, dd = g["per_link_B4"][k], g["per_link_detector"][k]
        for c, w in zip(("High", "Medium", "Low"), cc):
            T.check(f"L{k+1} TEST windows {c}", e["class_counts"][c], w, 0)
        for m, w in (("recall_High", rh), ("recall_Medium", rm), ("recall_Low", rl), ("fpr_binary", fp), ("fnr_binary", fn)):
            T.check(f"L{k+1} B4 {m}", e[m][0], w, 3)
        T.check(f"L{k+1} detector fpr", dd["fpr_binary"][0], dfp, 3)
        T.check(f"L{k+1} detector fnr", dd["fnr_binary"][0], dfn, 3)
    T.check("TEST windows total", sum(sum(e["class_counts"].values()) for e in g["per_link_B4"]), 9693, 0)
    T.check("B4 JFI over link macro-recall", g["pooled"]["B4_Fuzzy"]["jfi_over_link_macro_recall"][0], 0.932, 3)
    T.check("B4 worst-link macro-recall", min(e["macro_recall"][0] for e in g["per_link_B4"]), 0.361, 3)
    w = g["welch"]
    T.check("Welch t B4 vs B3 BA", w["B4_Fuzzy_vs_B3_FedProx_balanced_acc_binary"][0], 5.66, 2)
    for key, pv in (("B4_Fuzzy_vs_B3_FedProx_balanced_acc_binary", 0.009), ("B4_Fuzzy_vs_B3_FedProx_macro_f1", 0.117),
                    ("B4_Fuzzy_vs_B3_FedProx_msr_gt", 0.110), ("B4_Fuzzy_vs_B1_Independent_balanced_acc_binary", 0.370)):
        T.check(f"Welch p {key}", w[key][1], pv, 3)
    cal = g["detector_calibration"]["pooled"]
    T.check("detector ECE", cal["ece"], 0.223, 3)
    T.check("detector mean confidence", cal["mean_conf"], 0.918, 3)
    T.check("detector accuracy", cal["accuracy"], 0.701, 3)
    T.check("DIAD capture files", len(load("reeval_diad", "data", "manifest.json")["files"]), 122, 0)
    return T


def t_gt_cic():
    T = Table("gt_cic", "Ground-truth record-level CICIoT2023 re-evaluation by part file (tab:gt_cic, tab:gt_cic_links, text)")
    g = load("reeval_cic", "paper_tables_gt.json")
    paper = {"B1_Independent": (0.999, 0.000, 0.999, 0.000, 0.999, 0.000, 0.999, 0.000, 0.001, 0.000, 0.000, 0.000, 1.000, 0.000),
             "B2_FedAvg":      (0.935, 0.063, 0.935, 0.063, 0.934, 0.064, 0.931, 0.058, 0.101, 0.089, 0.037, 0.063, 0.935, 0.063),
             "B3_FedProx":     (0.978, 0.016, 0.978, 0.016, 0.978, 0.016, 0.985, 0.013, 0.005, 0.002, 0.024, 0.025, 0.979, 0.016),
             "B4_Fuzzy":       (0.984, 0.013, 0.984, 0.013, 0.984, 0.013, 0.989, 0.013, 0.008, 0.006, 0.013, 0.022, 0.985, 0.013)}
    cols = ["msr_gt", "macro_recall", "macro_f1", "balanced_acc_binary", "fpr_binary", "fnr_binary", "agreement_with_detector"]
    for p_, vals in paper.items():
        for j, m in enumerate(cols):
            T.check(f"{p_} {m} mean", g["pooled"][p_][m][0], vals[2 * j], 3)
            T.check(f"{p_} {m} sd", g["pooled"][p_][m][1], vals[2 * j + 1], 3)
    for m, w in zip(cols[:-1], (0.999, 0.999, 0.999, 0.999, 0.001, 0.000)):
        T.check(f"Detector_only {m}", g["pooled"]["Detector_only"][m][0], w, 3)
    T.check("B1 agreement with detector (text, %)", 100 * g["pooled"]["B1_Independent"]["agreement_with_detector"][0], 99.96, 2)
    T.check("TEST windows total", sum(sum(e["class_counts"].values()) for e in g["per_link_B4"]), 8580, 0)
    T.check("B4 worst-link macro-recall (Edge-L)", g["per_link_B4"][3]["macro_recall"][0], 0.951, 3)
    links = [((1144, 553, 260), 0.999, 0.921, 1.000, 0.000, 0.026, 0.000, 0.000),
             ((915, 369, 519), 0.998, 0.993, 1.000, 0.000, 0.002, 0.000, 0.000),
             ((229, 1107, 391), 1.000, 0.974, 0.997, 0.003, 0.021, 0.000, 0.000),
             ((114, 277, 1040), 1.000, 0.872, 0.980, 0.020, 0.000, 0.003, 0.000),
             ((458, 554, 650), 1.000, 0.999, 0.996, 0.004, 0.000, 0.000, 0.000)]
    for k, (cc, rh, rm, rl, fp, fn, dfp, dfn) in enumerate(links):     # tab:gt_cic_links
        e, dd = g["per_link_B4"][k], g["per_link_detector"][k]
        for c, w_ in zip(("High", "Medium", "Low"), cc):
            T.check(f"L{k+1} TEST windows {c}", e["class_counts"][c], w_, 0)
        for m, w_ in (("recall_High", rh), ("recall_Medium", rm), ("recall_Low", rl), ("fpr_binary", fp), ("fnr_binary", fn)):
            T.check(f"L{k+1} B4 {m}", e[m][0], w_, 3)
        T.check(f"L{k+1} detector fpr", dd["fpr_binary"][0], dfp, 3)
        T.check(f"L{k+1} detector fnr", dd["fnr_binary"][0], dfn, 3)
    T.check("B4 Edge-L Medium recall", g["per_link_B4"][3]["recall_Medium"][0], 0.872, 3)
    w = g["welch"]
    for key, pv in (("B4_Fuzzy_vs_B3_FedProx_balanced_acc_binary", 0.736), ("B4_Fuzzy_vs_B3_FedProx_macro_f1", 0.673),
                    ("B4_Fuzzy_vs_B1_Independent_balanced_acc_binary", 0.297), ("B4_Fuzzy_vs_B1_Independent_macro_f1", 0.173)):
        T.check(f"Welch p {key}", w[key][1], pv, 3)
    cal = g["detector_calibration"]["pooled"]
    T.check("detector ECE", cal["ece"], 0.0007, 4)
    T.check("detector mean confidence", cal["mean_conf"], 0.999, 3)
    T.check("detector accuracy", cal["accuracy"], 0.999, 3)
    man = load("reeval_cic", "data", "manifest.json")
    T.check("CIC part files", len(man["files"]), 169, 0)
    for sp, n in (("train", 118), ("val", 25), ("test", 26)):
        T.check(f"CIC part files {sp}", sum(f["split"] == sp for f in man["files"]), n, 0)
    # seed 42 trained twice (text): first run kept as evaluation_test_original_2026-11-18.json
    for fname, vals in (("evaluation_test_original_2026-11-18.json", (0.906, 0.931, 0.940)),
                        ("evaluation_test.json", (0.997, 0.996, 0.995))):
        r = load("reeval_cic", "seed_42", fname)
        for p_, v in zip(("B2_FedAvg", "B3_FedProx", "B4_Fuzzy"), vals):
            T.check(f"seed 42 {fname[:24]} {p_} macro-recall", r["phases"][p_]["pooled"]["dqn"]["macro_recall"], v, 3)
    return T


def t_fidelity():
    T = Table("fidelity", "Decision-level rule-vs-policy fidelity on the ground-truth splits (tab:fidelity, text)")
    paper = {"reeval_diad": [(0.849, 0.432, 0.514), (0.896, 0.425, 0.512), (0.161, 0.244, 0.745), (0.160, 0.103, 0.808),
                             (0.478, 0.458, 0.864), (0.507, 0.331, 0.690)],
             "reeval_cic": [(0.717, 0.717, 0.977), (0.795, 0.795, 0.998), (0.359, 0.359, 0.982), (0.817, 0.806, 0.961),
                            (0.665, 0.667, 0.998), (0.668, 0.667, 0.984)]}
    for root, rows in paper.items():
        f = load(root, "fidelity.json")
        seeds = list(f["per_seed"])
        for k, (fid, racc, pacc) in enumerate(rows[:5]):
            v = [f["per_seed"][s][k] for s in seeds]
            for lab, key, w in (("fidelity", "rule_eq_dqn", fid), ("rule acc", "rule_eq_opt", racc), ("policy acc", "dqn_eq_opt", pacc)):
                T.check(f"{root} L{k+1} {lab}", float(np.mean([x[key] for x in v])), w, 3)
        pw = f["pooled_window_weighted"]
        for lab, key, w in zip(("fidelity", "rule acc", "policy acc"), ("rule_eq_dqn", "rule_eq_opt", "dqn_eq_opt"), rows[5]):
            T.check(f"{root} all windows {lab}", pw[key], w, 3)
        T.check(f"{root} share of windows with a firing rule", pw["fired"], 1.0, 3)
        C = sum(np.array(l["confusion_rule_x_dqn"]) for s in seeds for l in f["per_seed"][s]).sum(1)
        if root == "reeval_cic":
            T.check("CIC windows with rule action RATE_LIMIT", int(C[1]), 0, 0)
        else:
            T.check("DIAD rule action RATE_LIMIT (text, %)", 100 * C[1] / C.sum(), 2.0, 1)
            T.check("DIAD rule action BLOCK (text, %)", 100 * C[2] / C.sum(), 74.6, 1)
    return T


def t_variants():
    T = Table("variants", "Matched B4 controls on the ground-truth splits (tab:variants, sec:r12_variants text)")
    seeds = (42, 123, 2026)

    def x(root, v, m):
        return np.array([load(root, f"seed_{s}", "variants", v, "evaluation_test.json")["B4"]["pooled"]["dqn"][m]
                         for s in seeds], dtype=float)

    # (macro-recall mean, sd, paired p vs rules, BA, FPR, FNR) as printed in tab:variants
    paper = {"reeval_diad": {"rules": (0.728, 0.010, None, 0.793, 0.381, 0.034),
                             "nofuzzy": (0.710, 0.024, 0.44, 0.796, 0.372, 0.037),
                             "shuffled": (0.714, 0.026, 0.56, 0.796, 0.370, 0.037),
                             "random": (0.710, 0.026, 0.47, 0.793, 0.380, 0.035),
                             "lookup": (0.684, 0.040, 0.22, 0.790, 0.385, 0.035),
                             "noL9": (0.687, 0.023, 0.10, 0.793, 0.377, 0.037),
                             "full": (0.706, 0.025, 0.38, 0.791, 0.383, 0.034),
                             "link_only": (0.693, 0.025, 0.19, 0.780, 0.383, 0.056),
                             "pbrs": (0.707, 0.021, 0.35, 0.793, 0.380, 0.035),
                             "scalar": (0.702, 0.042, 0.31, 0.798, 0.365, 0.040)},
             "reeval_cic": {"rules": (0.971, 0.029, None, 0.980, 0.011, 0.029),
                            "nofuzzy": (0.982, 0.019, 0.25, 0.985, 0.011, 0.019),
                            "shuffled": (0.975, 0.038, 0.73, 0.979, 0.010, 0.031),
                            "random": (0.979, 0.027, 0.25, 0.984, 0.005, 0.027),
                            "lookup": (0.969, 0.025, 0.74, 0.983, 0.006, 0.027),
                            "noL9": (0.971, 0.031, 0.96, 0.975, 0.016, 0.034),
                            "full": (0.961, 0.029, 0.49, 0.961, 0.043, 0.035),
                            "link_only": (0.977, 0.031, 0.46, 0.982, 0.005, 0.030),
                            "pbrs": (0.977, 0.021, 0.40, 0.984, 0.009, 0.022),
                            "scalar": (0.988, 0.006, 0.33, 0.988, 0.013, 0.010)}}
    for root, rows in paper.items():
        base = x(root, "rules", "macro_recall")
        for v, (mr, sd, p, ba, fpr, fnr) in rows.items():
            a = x(root, v, "macro_recall")
            lab = f"{root} {v}"
            T.check(lab + " macro-recall mean", a.mean(), mr, 3)
            T.check(lab + " macro-recall sd", a.std(ddof=1), sd, 3)
            if p is not None:
                T.check(lab + " paired p vs rules", stats.ttest_rel(base, a).pvalue, p, 2)
            T.check(lab + " BA", x(root, v, "balanced_acc_binary").mean(), ba, 3)
            T.check(lab + " FPR", x(root, v, "fpr_binary").mean(), fpr, 3)
            T.check(lab + " FNR", x(root, v, "fnr_binary").mean(), fnr, 3)
    # numbers quoted in the running text
    T.check("DIAD noL9 macro-recall p (text)", stats.ttest_rel(x("reeval_diad", "rules", "macro_recall"),
                                                                x("reeval_diad", "noL9", "macro_recall")).pvalue, 0.105, 3)
    T.check("DIAD noL9 lower on every seed (text)", float(all(x("reeval_diad", "noL9", "macro_recall")
                                                              < x("reeval_diad", "rules", "macro_recall"))), 1.0, 0)
    T.check("DIAD scalar BA paired p (text)", stats.ttest_rel(x("reeval_diad", "rules", "balanced_acc_binary"),
                                                               x("reeval_diad", "scalar", "balanced_acc_binary")).pvalue, 0.021, 3)
    # Holm correction over the nine comparisons per dataset and metric (caption + text)
    others = [v for v in paper["reeval_diad"] if v != "rules"]
    adj = []
    for root in paper:
        for m in ("macro_recall", "balanced_acc_binary"):
            ps = [stats.ttest_rel(x(root, "rules", m), x(root, v, m)).pvalue for v in others]
            order, run, q = sorted(range(len(ps)), key=lambda i: ps[i]), 0.0, [0.0] * len(ps)
            for r, i in enumerate(order):
                run = max(run, min(1.0, (len(ps) - r) * ps[i])); q[i] = run
            adj += q
            if root == "reeval_diad" and m == "balanced_acc_binary":
                T.check("DIAD scalar BA Holm-adjusted p (text)", q[others.index("scalar")], 0.19, 2)
    T.check("smallest Holm-adjusted p, macro-recall/BA (caption)", min(adj), 0.19, 2)
    for root, w in (("reeval_diad", 0.019), ("reeval_cic", 0.011)):
        base = x(root, "rules", "macro_recall").mean()
        T.check(f"{root} max |change| nofuzzy/shuffled/random (text)",
                max(abs(x(root, v, "macro_recall").mean() - base) for v in ("nofuzzy", "shuffled", "random")), w, 3)
    T.check("DIAD random macro-recall p (text)", stats.ttest_rel(x("reeval_diad", "rules", "macro_recall"),
                                                                 x("reeval_diad", "random", "macro_recall")).pvalue, 0.47, 2)
    T.check("DIAD lookup lower on 2 of 3 seeds (text)", float(sum(x("reeval_diad", "lookup", "macro_recall")
                                                              < x("reeval_diad", "rules", "macro_recall"))), 2.0, 0)
    return T


def t_stability():
    T = Table("stability", "Explanation stability and counterfactual consistency (tab:stability, sec:r11_stability text)")
    paper = {"reeval_diad": {"policy": (0.982, 0.962, 0.929), "rule": (0.995, 0.990, 0.981), "fid": (0.508, 0.508, 0.510),
                             "clean": 0.507, "cf_n": 135678, "chg": 0.426, "fol": 0.374, "ffn": 57685, "ffol": 0.326,
                             "seed_range": (0.27, 0.37)},
             "reeval_cic": {"policy": (0.998, 0.997, 0.990), "rule": (1.000, 1.000, 1.000), "fid": (0.668, 0.668, 0.669),
                            "clean": 0.668, "cf_n": 126231, "chg": 0.339, "fol": 0.263, "ffn": 86703, "ffol": 0.202,
                            "seed_range": (0.13, 0.32)}}
    for root, w in paper.items():
        f = load(root, "stability.json")
        P = f["pooled"]
        T.check(f"{root} policy reproduced on every window", P["policy_reproduced_min"], 1.0, 3)
        T.check(f"{root} fidelity without change = tab:fidelity", P["fidelity_clean"], w["clean"], 3)
        for i, e in enumerate((0.05, 0.1, 0.2)):
            T.check(f"{root} eps={e} policy unchanged", P[f"policy_same_{e}"], w["policy"][i], 3)
            T.check(f"{root} eps={e} rule unchanged", P[f"rule_same_{e}"], w["rule"][i], 3)
            T.check(f"{root} eps={e} fidelity after noise", P[f"fidelity_{e}"], w["fid"][i], 3)
        T.check(f"{root} counterfactual cases", P["cf_n"], w["cf_n"], 0)
        T.check(f"{root} cf policy changed", P["cf_policy_changed"], w["chg"], 3)
        T.check(f"{root} cf policy kept action (text, %)", 100 * (1 - P["cf_policy_changed"]), 100 * (1 - w["chg"]), 1)
        T.check(f"{root} cf policy follows rule", P["cf_policy_follows_rule"], w["fol"], 3)
        T.check(f"{root} cf faithful cases", P["cf_faithful_n"], w["ffn"], 0)
        T.check(f"{root} cf faithful follows rule", P["cf_faithful_policy_follows_rule"], w["ffol"], 3)
        per = []
        for rows in f["per_seed"].values():
            fn = sum(r["cf_faithful_n"] for r in rows)
            per.append(sum(r["cf_faithful_policy_follows_rule"] * r["cf_faithful_n"] for r in rows) / fn)
        T.check(f"{root} per-seed faithful follows min (text)", min(per), w["seed_range"][0], 2)
        T.check(f"{root} per-seed faithful follows max (text)", max(per), w["seed_range"][1], 2)
    T.check("largest state reproduction error (text)", max(load(r, "stability.json")["checks"]["max_abs_state_error"]
                                                        for r in paper), 0.0015, 4)
    return T


def t_compute():
    T = Table("compute", "Absolute compute costs quoted in limitation L5 (experiments/compute_profile.json)")
    p = load("compute_profile.json")
    D = p["datasets"]
    d0 = D["reeval_diad"]
    T.check("detector parameters", d0["detector_params"], 127107, 0)
    T.check("detector KiB", d0["detector_bytes"] / 1024, 497, 0)
    T.check("DQN parameters", d0["dqn_params"], 14147, 0)
    T.check("DQN KiB", d0["dqn_bytes"] / 1024, 55, 0)
    T.check("communication per round KiB", d0["comm_per_round_bytes"] / 1024, 553, 0)
    mine = [l["rule_mining_s"] for v in D.values() for l in v["links"].values()]
    T.check("rule mining min s/link", min(mine), 0.1, 1); T.check("rule mining max s/link", max(mine), 0.6, 1)
    fz = [v["summary"]["cpu"]["fuzzy_infer_ms_training_only"] for v in D.values()]
    T.check("rule inference min ms/transition", min(fz), 0.005, 3); T.check("rule inference max ms/transition", max(fz), 0.013, 3)
    for r, v in D.items():
        s = v["summary"]["cpu"]
        T.check(f"{r} CPU decision ms", s["decision_total_ms"], 2.0, 1)
        T.check(f"{r} CPU detector ms", s["detector_ms"], 1.9, 1)
        T.check(f"{r} CPU DQN ms", s["dqn_ms"], {"reeval_diad": 0.04, "reeval_cic": 0.05}[r], 2)
        T.fail += not v["summary"]["cuda"]["decision_total_ms"] >= s["decision_total_ms"]
        T.rows.append(f"  {'ok ' if v['summary']['cuda']['decision_total_ms'] >= s['decision_total_ms'] else 'XX '} "
                      f"{r + ' GPU batch-1 not faster than CPU':52s}")
    cpu = [v["summary"]["cpu"]["throughput_windows_per_s"] for v in D.values()]
    gpu = [v["summary"]["cuda"]["throughput_windows_per_s"] for v in D.values()]
    T.check("CPU throughput min (x100 windows/s)", min(cpu) / 100, 52, 0); T.check("CPU throughput max (x100)", max(cpu) / 100, 58, 0)
    T.check("GPU throughput min (x1000 windows/s)", min(gpu) / 1000, 46, 0); T.check("GPU throughput max (x1000)", max(gpu) / 1000, 51, 0)
    T.check("peak GPU memory GB", p["peak_cuda_mb"] / 1024, 1.1, 1)
    return T


TABLES = {"phase_msr": t_phase_msr, "balanced_metrics": t_balanced, "phase_b0": t_phase_b0, "stats": t_stats,
          "lambda_ablation": t_lambda, "lambda_mu_sweep": t_lambda_mu, "topsis_cc": t_topsis, "rules": t_rules,
          "strategy_ab": t_strategy_ab, "rls": t_rls, "multiseed": t_multiseed, "ablation_6cell": t_ablation,
          "text": t_text, "fuzzy_activity": t_fuzzy_activity, "role_partition": t_partition, "gt_diad": t_gt_diad, "gt_cic": t_gt_cic, "fidelity": t_fidelity,
          "stability": t_stability, "variants": t_variants, "compute": t_compute}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--table", choices=sorted(TABLES), help="check one table only")
    args = ap.parse_args()
    names = [args.table] if args.table else list(TABLES)
    fails = sum(TABLES[n]().report() for n in names)
    print(f"\n{'ALL TABLES MATCH' if fails == 0 else f'{fails} cell(s) differ'} ({len(names)} table group(s) checked)")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
