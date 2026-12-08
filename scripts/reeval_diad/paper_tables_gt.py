# -*- coding: utf-8 -*-
"""
Builds the two ground-truth tables of the manuscript (tab:gt_diad and
tab:gt_diad_links) from the per-seed evaluation files written by evaluate.py.

  python scripts/reeval_diad/paper_tables_gt.py [<root>]

Writes <root>/paper_tables_gt.json. Every number is a mean (and sample
standard deviation) over the seeds found in <root>/seed_*/evaluation_test.json.
"""
import glob, json, os, sys
from pathlib import Path
import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else PROJECT / "experiments" / "reeval_diad"
PHASES = ["B1_Independent", "B2_FedAvg", "B3_FedProx", "B4_Fuzzy"]
METRICS = ["msr_gt", "macro_recall", "macro_f1", "balanced_acc_binary", "fpr_binary", "fnr_binary"]
CLASSES = ["High", "Medium", "Low"]


def ms(v):
    v = np.asarray(v, float)
    return [float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0]


def ece(conf, hit, bins=15):
    edges = np.linspace(0.0, 1.0, bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1]), 0, bins - 1)
    return float(sum(abs(hit[idx == b].mean() - conf[idx == b].mean()) * (idx == b).mean()
                     for b in range(bins) if (idx == b).any()))


def main():
    files = sorted(glob.glob(str(ROOT / "seed_*" / "evaluation_test.json")))
    runs = [json.load(open(f)) for f in files]
    out = {"seeds": [r["seed"] for r in runs], "pooled": {}, "per_link_B4": [], "per_link_detector": []}
    for p in PHASES:
        row = {m: ms([r["phases"][p]["pooled"]["dqn"][m] for r in runs]) for m in METRICS}
        row["agreement_with_detector"] = ms([r["phases"][p]["pooled"]["agreement_with_mamba"] for r in runs])
        row["jfi_over_link_macro_recall"] = ms([r["phases"][p]["jfi_over_link_macro_recall"] for r in runs])
        out["pooled"][p] = row
    det = runs[0]["phases"]["B1_Independent"]["pooled"]["mamba_baseline"]   # deterministic, same for all seeds
    out["pooled"]["Detector_only"] = {m: [float(det[m]), 0.0] for m in METRICS}
    for key, src in (("per_link_B4", "dqn"), ("per_link_detector", "mamba_baseline")):
        for k in range(5):
            links = [r["phases"]["B4_Fuzzy"]["per_link"][k] for r in runs]
            e = {"link": links[0]["link_name"], "n": links[0][src]["n"],
                 "class_counts": links[0][src]["class_counts"]}
            for c in CLASSES:
                e[f"recall_{c}"] = ms([l[src]["recall"][c] for l in links])
            for m in ("macro_recall", "fpr_binary", "fnr_binary", "balanced_acc_binary"):
                e[m] = ms([l[src][m] for l in links])
            out[key].append(e)
    # Run-level Welch t-tests between phases (unit = seed).
    from scipy import stats
    out["welch"] = {}
    for a, b in (("B4_Fuzzy", "B3_FedProx"), ("B4_Fuzzy", "B1_Independent")):
        for m in ("balanced_acc_binary", "macro_f1", "msr_gt"):
            x = [r["phases"][a]["pooled"]["dqn"][m] for r in runs]
            y = [r["phases"][b]["pooled"]["dqn"][m] for r in runs]
            t = stats.ttest_ind(x, y, equal_var=False)
            out["welch"][f"{a}_vs_{b}_{m}"] = [float(t.statistic), float(t.pvalue)]
    # Calibration of the detector confidence that feeds R_conf: expected calibration
    # error (15 equal-width bins) of the max-softmax on the TEST windows.
    conf_all, hit_all = [], []
    out["detector_calibration"] = {}
    for k in range(5):
        fz = np.load(ROOT / "detectors" / f"link_{k}_features.npz")
        y = np.load(ROOT / "data" / f"link_{k}.npz", allow_pickle=True)["y_test"]
        p = fz["soft_test"]; conf = p.max(1); hit = (p.argmax(1) == y).astype(float)
        conf_all.append(conf); hit_all.append(hit)
        out["detector_calibration"][f"link_{k}"] = {"ece": ece(conf, hit), "mean_conf": float(conf.mean()),
                                                     "accuracy": float(hit.mean())}
    c, h = np.concatenate(conf_all), np.concatenate(hit_all)
    out["detector_calibration"]["pooled"] = {"ece": ece(c, h), "mean_conf": float(c.mean()), "accuracy": float(h.mean())}
    print("detector calibration", out["detector_calibration"]["pooled"])
    json.dump(out, open(ROOT / "paper_tables_gt.json", "w"), indent=1)
    for p, row in out["pooled"].items():
        print(f"{p:15s} " + "  ".join(f"{m}={row[m][0]:.3f}+-{row[m][1]:.3f}" for m in METRICS))
    for e in out["per_link_B4"]:
        print(e["link"], e["n"], " ".join(f"{m}={e[m][0]:.3f}" for m in
              ("recall_High", "recall_Medium", "recall_Low", "macro_recall", "fpr_binary", "fnr_binary")))
    for e in out["per_link_detector"]:
        print("det", e["link"], " ".join(f"{m}={e[m][0]:.3f}" for m in ("macro_recall", "fpr_binary", "fnr_binary")))


if __name__ == "__main__":
    main()
