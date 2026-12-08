# -*- coding: utf-8 -*-
"""
Stage 1 of the CICIoT2023 ground-truth re-evaluation: build labelled windows.

Same output format as scripts/reeval_diad/build_dataset.py, so the DIAD stages
2-5 (train_detectors, train_agents, evaluate, summarise) run unchanged with
--root experiments/reeval_cic.

Differences from the DIAD build, forced by the CICIoT2023 release:
  * The merged CSV files (part-*.csv) carry a per-row ground-truth label but no
    capture ID or timestamp. The split is therefore made BY PART FILE
    (70/15/15 of the 169 parts): no part contributes to two splits, but the
    split is record-level, not capture-disjoint.
  * A window is 20 consecutive rows of ONE class from ONE part file, in file
    order (there is no time order to restore).
  * Labels are the dataset's per-row labels mapped to severity:
      DDoS-*, Mirai-*            -> High (0)
      DoS-*                      -> Medium (1)
      Recon-*, VulnerabilityScan,
      BenignTraffic              -> Low (2)
    Spoofing, brute-force and web attacks are excluded (as in the main pipeline).
    Any other label stops the build.
  * A fixed number of rows per class is read from each part (ROWS_PER_PART),
    so the three classes are balanced; Recon is present in every split.

Output: <out>/link_<k>.npz with X_{train,val,test} (n,20,14) float32 scaled,
y_{train,val,test}, file_{train,val,test}; plus manifest.json.

  python scripts/reeval_cic/build_dataset_cic.py [--smoke]
  set CIC_RAW to the folder with the part-*.csv files if it is not the default.
"""
import argparse, json, os, random, time
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[2]
RAW = Path(os.environ.get("CIC_RAW", PROJECT.parent / "FL-RLMAMS" / "data" / "raw" / "ciciot2023"))
FEATURES = {  # unified name -> CICIoT2023 column (same map as scripts/data/unify_features.py)
    "flow_iat_mean": "IAT", "syn_flag_count": "syn_flag_number",
    "avg_pkt_size": "AVG", "pkt_len_max": "Max",
    "fwd_header_length": "Header_Length", "flow_duration": "flow_duration",
    "ack_flag_count": "ack_flag_number", "flow_packets_per_s": "Rate",
    "rst_flag_count": "rst_flag_number", "pkt_len_variance": "Variance",
    "fwd_packets_per_s": "Srate", "protocol_type": "Protocol Type",
    "pkt_len_min": "Min", "psh_flag_count": "psh_flag_number",
}
FEATURE_ORDER = list(FEATURES.keys())
EXCLUDED_PREFIX = ("MITM", "DNS_Spoofing", "DictionaryBruteForce", "SqlInjection", "BrowserHijacking",
                   "CommandInjection", "Backdoor_Malware", "XSS", "Uploading_Attack")
W = 20
ROWS_PER_PART = 2200          # per class and part file (~110 windows); smoke: /2
LINK_MIX = [(0.50, 0.30, 0.20), (0.40, 0.20, 0.40), (0.10, 0.60, 0.30),
            (0.05, 0.15, 0.80), (0.20, 0.30, 0.50)]   # same targets as the main partition


def severity(label):
    if label.startswith(("DDoS-", "Mirai-")):
        return 0
    if label.startswith("DoS-"):
        return 1
    if label.startswith("Recon-") or label in ("VulnerabilityScan", "BenignTraffic"):
        return 2
    if label.startswith(EXCLUDED_PREFIX):
        return -1
    raise ValueError(f"unknown CICIoT2023 label: {label!r}")


def log(m):
    print(m, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(PROJECT / "experiments" / "reeval_cic" / "data"))
    ap.add_argument("--split-seed", type=int, default=7)
    ap.add_argument("--smoke", action="store_true", help="few parts, fewer rows: quick end-to-end test")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(a.split_seed)
    t0 = time.time()

    parts = sorted(RAW.glob("part-*.csv"))
    if not parts:
        raise SystemExit(f"no part-*.csv files in {RAW} (set CIC_RAW)")
    rng.shuffle(parts)
    n = len(parts); n_tr = round(0.70 * n); n_va = round(0.15 * n)
    split_of = {p: ("train" if i < n_tr else "val" if i < n_tr + n_va else "test") for i, p in enumerate(parts)}
    if a.smoke:
        keep = [p for sp in ("train", "val", "test") for p in [q for q in parts if split_of[q] == sp][:2]]
        parts = keep
    per_part = ROWS_PER_PART // (2 if a.smoke else 1)   # smoke still needs >16 windows per link

    cols = list(FEATURES.values()) + ["label"]
    buckets = {sp: {c: [] for c in (0, 1, 2)} for sp in ("train", "val", "test")}
    manifest = {"files": [], "rows_per_part_per_class": per_part, "window": W, "split_seed": a.split_seed,
                "split_unit": "part file (record-level; CICIoT2023 has no capture IDs)"}
    for k, p in enumerate(parts, 1):
        df = pd.read_csv(p, usecols=cols, low_memory=False)
        df["label"] = df["label"].astype(str).str.strip()
        sev = df["label"].map(severity)
        entry = {"file": p.name, "split": split_of[p], "rows": {}, "windows": {}, "labels": {}}
        for c in (0, 1, 2):
            sub = df[sev == c].head(per_part)
            X = sub[list(FEATURES.values())].apply(pd.to_numeric, errors="coerce").to_numpy(np.float64)
            X[~np.isfinite(X)] = 0.0
            nw = len(X) // W
            buckets[split_of[p]][c].append((p.name, X[: nw * W].reshape(nw, W, X.shape[1])))
            entry["rows"][c], entry["windows"][c] = int(len(X)), int(nw)
            entry["labels"][c] = sub["label"].value_counts().to_dict()
        manifest["files"].append(entry)
        if k % 10 == 0 or k == len(parts):
            log(f"  read {k}/{len(parts)} part files  ({time.time()-t0:.0f}s)")

    # transform: sign-preserving log1p, then standardisation fitted on TRAIN only
    tr_all = np.concatenate([w for c in (0, 1, 2) for _, w in buckets["train"][c]]).reshape(-1, len(FEATURES))
    f = lambda x: np.sign(x) * np.log1p(np.abs(x))
    mu, sd = f(tr_all).mean(0), f(tr_all).std(0) + 1e-8
    scale = lambda w: ((f(w) - mu) / sd).astype(np.float32)
    manifest["scaler"] = {"mean": mu.tolist(), "std": sd.tolist(), "transform": "sign*log1p then z-score (train only)"}

    # allocate each class's windows to the 5 links in contiguous chunks (same rule as DIAD)
    links = [{sp: {"X": [], "y": [], "f": []} for sp in ("train", "val", "test")} for _ in range(5)]
    for sp in ("train", "val", "test"):
        for c in (0, 1, 2):
            items = [(name, w) for name, Xw in buckets[sp][c] for w in Xw]
            if not items:
                continue
            wts = np.array([LINK_MIX[k][c] for k in range(5)]); wts = wts / wts.sum()
            cuts = np.floor(np.cumsum(wts) * len(items)).astype(int); cuts[-1] = len(items)
            start = 0
            for k in range(5):
                for name, w in items[start:cuts[k]]:
                    links[k][sp]["X"].append(scale(w)); links[k][sp]["y"].append(c); links[k][sp]["f"].append(name)
                start = cuts[k]
    summary = {}
    for k in range(5):
        d = {}
        for sp in ("train", "val", "test"):
            X = np.stack(links[k][sp]["X"]) if links[k][sp]["X"] else np.zeros((0, W, len(FEATURES)), np.float32)
            d[f"X_{sp}"] = X
            d[f"y_{sp}"] = np.array(links[k][sp]["y"], dtype=np.int64)
            d[f"file_{sp}"] = np.array(links[k][sp]["f"])
        np.savez_compressed(out / f"link_{k}.npz", **d)
        summary[f"link_{k}"] = {sp: np.bincount(d[f"y_{sp}"], minlength=3).tolist() for sp in ("train", "val", "test")}
        log(f"  link_{k}: " + "  ".join(f"{sp}={summary[f'link_{k}'][sp]}" for sp in ("train", "val", "test")))
    manifest["class_counts_per_link_[High,Medium,Low]"] = summary
    manifest["feature_order"] = FEATURE_ORDER
    json.dump(manifest, open(out / "manifest.json", "w"), indent=1)
    log(f"done in {time.time()-t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
