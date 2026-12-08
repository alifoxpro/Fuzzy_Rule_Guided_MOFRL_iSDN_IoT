# -*- coding: utf-8 -*-
"""
Absolute compute measurements for the ground-truth pipelines (assessment U5 /
Section 8): no training, only timing and sizing of the trained artefacts.

Per dataset root (reeval_diad, reeval_cic), seed 42, phase B4 models:
  * model sizes: Mamba detector and DQN (parameters, fp32 bytes)
  * communication per federated round: DQN weights up + down for 5 clients
  * per-decision latency (batch 1, median / p95) on CPU and GPU:
      detector forward on one 20-record window, state construction,
      DQN forward, fuzzy rule inference (training-time only)
  * batched TEST throughput (windows / s) for detector + DQN
  * AFRAS-FL rule-mining wall time per link (fresh run in a temporary folder)
  * peak process RSS and peak CUDA memory

  python scripts/reeval_diad/profile_compute.py
Writes experiments/compute_profile.json.
"""
import json, os, platform, sys, tempfile, time
from pathlib import Path
import numpy as np
import psutil
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import train_agents as TA                      # noqa: E402  (puts training/ on sys.path)
B = TA.B
from train_isolated import MambaOnlyModel      # noqa: E402

EXP = Path(__file__).resolve().parents[2] / "experiments"
SEED, N_LAT, WARM = 42, 2000, 200
PROC = psutil.Process()


def stats_ms(ts):
    a = np.asarray(ts) * 1e3
    return {"median_ms": float(np.median(a)), "p95_ms": float(np.percentile(a, 95)), "n": len(a)}


def time_calls(fn, args_list):
    for a in args_list[:WARM]:
        fn(a)
    out = []
    for a in args_list[WARM:WARM + N_LAT]:
        t = time.perf_counter(); fn(a); out.append(time.perf_counter() - t)
    return stats_ms(out)


def nbytes(model):
    return int(sum(p.numel() * p.element_size() for p in model.state_dict().values()))


def nparams(model):
    return int(sum(p.numel() for p in model.parameters()))


@torch.no_grad()
def profile_root(root_name):
    root = EXP / root_name
    manifest = json.load(open(root / "data" / "manifest.json"))
    TA.FEATURE_ORDER = manifest["feature_order"]
    TA.set_seed(SEED)
    B.USE_RLS = True
    sd = root / f"seed_{SEED}"
    res = {"links": {}}
    devs = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    lat = {dv: {"detector": [], "dqn": [], "state": [], "fuzzy": []} for dv in devs}
    thr = {dv: [] for dv in devs}
    mining = []
    for k in range(5):
        ln = B.LINK_NAMES[k]
        d = np.load(root / "data" / f"link_{k}.npz", allow_pickle=True)
        fz = np.load(root / "detectors" / f"link_{k}_features.npz")
        Xte = d["X_test"].astype(np.float32)
        det_sd = torch.load(root / "detectors" / f"link_{k}_mamba.pt", map_location="cpu", weights_only=True)
        dqn_sd = torch.load(sd / "fuzzy_retrain" / ln / "best_dqn.pt", map_location="cpu", weights_only=True)

        # state construction on the TEST environment (same code path as evaluation)
        env = B.SDNEnvironmentB(X_windows=Xte, y_windows=d["y_test"], mamba_softmax=fz["soft_test"],
                                mamba_embed_pca=fz["pca_test"], link_idx=k, feature_order=TA.FEATURE_ORDER,
                                fuzzy_engine=None, use_mosar=True, use_fuzzy_reward=False,
                                max_steps=B.MAX_STEPS_PER_EPISODE)
        env.reset()
        states, st_t = [], []
        for i in range(min(len(env.episode_indices), WARM + N_LAT)):
            env.step_idx = i
            t = time.perf_counter(); s = env._get_state(); st_t.append(time.perf_counter() - t)
            states.append(s)
        while len(states) < WARM + N_LAT:
            states += states
        st = stats_ms(st_t[WARM:] if len(st_t) > WARM else st_t)

        # fuzzy inference with the deployed (cached) rule base on TEST window means
        eng = TA.mine_rules(k, d["X_train"], d["y_train"], sd / "afras_fl" / ln)
        Xm = d["X_test"].mean(axis=1)
        top2 = np.argsort(-d["X_train"].mean(axis=1).var(axis=0))[:2]
        fvals = list(Xm[:, top2].astype(np.float32))
        while len(fvals) < WARM + N_LAT:
            fvals += fvals
        fu = time_calls(eng.infer, fvals)

        # fresh rule mining (no cache) for the wall time of phases P1-P7
        with tempfile.TemporaryDirectory() as tmp:
            Xtr_m = d["X_train"].mean(axis=1)
            names = [TA.FEATURE_ORDER[i] for i in top2]
            t = time.perf_counter()
            B.AFRASFLPipeline(Xtr_m[:, top2].astype(np.float32), d["y_train"].astype(np.int64),
                              names, ln, tmp).run_all()
            mining.append(time.perf_counter() - t)

        link = {"test_windows": int(len(Xte)), "window_shape": list(Xte.shape[1:]),
                "state_construction": st, "fuzzy_inference": fu, "rule_mining_s": mining[-1],
                "n_rules": len(eng.rules)}
        for dv in devs:
            det = MambaOnlyModel(n_features=Xte.shape[2], n_classes=3); det.load_state_dict(det_sd); det.to(dv).eval()
            q = B.DQNNetwork(B.STATE_DIM, B.N_ACTIONS); q.load_state_dict(dqn_sd); q.to(dv).eval()
            if k == 0:
                res["detector_params"], res["detector_bytes"] = nparams(det), nbytes(det)
                res["dqn_params"], res["dqn_bytes"] = nparams(q), nbytes(q)
            xs = [torch.from_numpy(Xte[i % len(Xte)][None]).to(dv) for i in range(WARM + N_LAT)]
            ss = [torch.from_numpy(states[i][None]).to(dv) for i in range(WARM + N_LAT)]
            sync = torch.cuda.synchronize if dv == "cuda" else (lambda: None)

            def fdet(x):
                det(x); sync()

            def fq(s):
                q(s).argmax(1); sync()
            link[f"detector_{dv}"] = time_calls(fdet, xs)
            link[f"dqn_{dv}"] = time_calls(fq, ss)
            # batched TEST pass: detector + DQN over all TEST windows, batch 1024
            Xt = torch.from_numpy(Xte); S = torch.from_numpy(np.stack(states[:len(Xte)] if len(states) >= len(Xte)
                                                                    else (states * (len(Xte) // len(states) + 1))[:len(Xte)]))
            sync(); t = time.perf_counter()
            for i in range(0, len(Xt), 1024):
                det(Xt[i:i + 1024].to(dv)); q(S[i:i + 1024].to(dv)).argmax(1)
            sync(); link[f"throughput_{dv}_windows_per_s"] = len(Xt) / (time.perf_counter() - t)
            for key in ("detector", "dqn"):
                lat[dv][key].append(link[f"{key}_{dv}"]["median_ms"])
            thr[dv].append(link[f"throughput_{dv}_windows_per_s"])
        for dv in devs:
            lat[dv]["state"].append(st["median_ms"]); lat[dv]["fuzzy"].append(fu["median_ms"])
        res["links"][ln] = link
        print(f"  {root_name} {ln}: det cpu {link['detector_cpu']['median_ms']:.3f} ms, dqn cpu "
              f"{link['dqn_cpu']['median_ms']:.3f} ms, fuzzy {fu['median_ms']:.4f} ms, mining {mining[-1]:.1f} s",
              flush=True)

    res["comm_per_round_bytes"] = 2 * 5 * res["dqn_bytes"]          # 5 uploads + 5 downloads of DQN weights
    res["summary"] = {dv: {"detector_ms": float(np.mean(lat[dv]["detector"])),
                           "state_ms": float(np.mean(lat[dv]["state"])),
                           "dqn_ms": float(np.mean(lat[dv]["dqn"])),
                           "decision_total_ms": float(np.mean(lat[dv]["detector"]) + np.mean(lat[dv]["state"])
                                                      + np.mean(lat[dv]["dqn"])),
                           "fuzzy_infer_ms_training_only": float(np.mean(lat[dv]["fuzzy"])),
                           "throughput_windows_per_s": float(np.mean(thr[dv]))} for dv in devs}
    res["rule_mining_s_per_link"] = {"mean": float(np.mean(mining)), "max": float(np.max(mining)),
                                     "total_5_links": float(np.sum(mining))}
    return res


def main():
    out = {"hardware": {"cpu": platform.processor(), "cpu_threads": os.cpu_count(),
                        "ram_gb": round(psutil.virtual_memory().total / 2**30, 1),
                        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                        "torch": torch.__version__, "torch_threads": torch.get_num_threads()},
           "seed": SEED, "phase": "B4 (fuzzy_retrain/best_dqn.pt)", "datasets": {}}
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    for r in ("reeval_diad", "reeval_cic"):
        out["datasets"][r] = profile_root(r)
    out["peak_rss_mb"] = PROC.memory_info().peak_wset / 2**20 if hasattr(PROC.memory_info(), "peak_wset") \
        else PROC.memory_info().rss / 2**20
    out["peak_cuda_mb"] = torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else None
    json.dump(out, open(EXP / "compute_profile.json", "w"), indent=1)
    for r, v in out["datasets"].items():
        print(f"\n== {r}: detector {v['detector_params']:,} params ({v['detector_bytes']/1024:.0f} KiB), "
              f"DQN {v['dqn_params']:,} params ({v['dqn_bytes']/1024:.1f} KiB), "
              f"comm/round {v['comm_per_round_bytes']/1024:.0f} KiB, mining {v['rule_mining_s_per_link']}")
        for dv, s in v["summary"].items():
            print(f"   {dv}: " + ", ".join(f"{k}={x:.4g}" for k, x in s.items()))
    print(f"\npeak RSS {out['peak_rss_mb']:.0f} MB, peak CUDA {out['peak_cuda_mb']} MB")
    print("wrote experiments/compute_profile.json")


if __name__ == "__main__":
    main()
