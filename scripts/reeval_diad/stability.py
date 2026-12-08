# -*- coding: utf-8 -*-
"""
Stability and counterfactual consistency of the rule explanations
(assessment recommendation U4; complements fidelity.py, M11/G10).

For every TEST window of every link and seed of a ground-truth root, the B4
policy is evaluated in the same lock-step pass as evaluate.py; the state of
each decision is recorded. Inputs are then changed and pushed through the
whole decision path again (Mamba detector -> PCA-16 embedding -> state ->
DQN), keeping the history parts of the state (entropy, severity ratio,
neighbour flags) as recorded:

1. Stability under input noise. Every record of a window gets Gaussian noise
   of eps x (TRAIN standard deviation of the feature), eps in EPS. Reported:
   share of windows whose policy action is unchanged, whose rule action is
   unchanged, and fidelity (rule action = policy action) after the noise.

2. Counterfactual consistency. The two rule features of a window are shifted
   (same shift on every record) so that their window means sit on each
   membership centre (3 x 3 = 9 targets). Whenever the rule base then
   recommends a different action than before, we check whether the policy
   also changes, and whether it moves to the action the rules now recommend.
   A faithful explanation would predict the policy's response to such an
   intervention.

  python scripts/reeval_diad/stability.py experiments/reeval_diad
Writes <root>/stability.json.
"""
import json, sys
from pathlib import Path
import numpy as np
import torch
from sklearn.decomposition import PCA

HERE = Path(__file__).resolve().parent
TRAIN_DIR = HERE.parent / "training"
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(TRAIN_DIR)); sys.path.insert(0, str(TRAIN_DIR.parent / "data"))
import train_rl_multiagent_StrategyB as B          # noqa: E402
from train_isolated import MambaOnlyModel           # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
EPS = (0.05, 0.10, 0.20)
TERMS = ("Low", "Medium", "High")
DET_SEED = 42                                       # train_detectors.py default (PCA random_state)


@torch.no_grad()
def embed(model, X):
    sm, em = [], []
    for i in range(0, len(X), 2048):
        x = model.mamba(model.input_proj(torch.tensor(X[i:i + 2048]).to(DEV)))[:, -1, :]
        em.append(x.cpu().numpy()); sm.append(torch.softmax(model.fc(x), -1).cpu().numpy())
    return np.concatenate(sm), np.concatenate(em)


@torch.no_grad()
def policy(q, S):
    return q(torch.tensor(S, dtype=torch.float32).to(DEV)).argmax(1).cpu().numpy()


def lockstep(envs, agents, seed):
    """evaluate_on_test.run_full_pass, recording window index, action and state of each decision."""
    rng = np.random.default_rng(seed)
    orders = [rng.permutation(e.n_windows) for e in envs]
    out = [{"idx": [], "a": [], "s": []} for _ in envs]
    n_chunks = max(int(np.ceil(len(o) / e.max_steps)) for o, e in zip(orders, envs))
    for c in range(n_chunks):
        states, active = [None] * len(envs), []
        for i, e in enumerate(envs):
            chunk = orders[i][c * e.max_steps:(c + 1) * e.max_steps]
            if len(chunk) == 0:
                continue
            e.reset(); e.episode_indices = chunk; states[i] = e._get_state(); active.append(i)
        done = {i: False for i in active}
        while not all(done.values()):
            for i in active:
                if done[i]:
                    continue
                e = envs[i]; idx = e.episode_indices[e.step_idx]
                act = agents[i].select_action(states[i], eval_mode=True)
                q = agents[i].get_q_values(states[i])
                out[i]["idx"].append(int(idx)); out[i]["a"].append(int(act)); out[i]["s"].append(states[i].copy())
                nxt, _, d, _ = e.step(act, q_values=q)
                states[i], done[i] = nxt, d
    return [{k: np.asarray(v) for k, v in r.items()} for r in out]


class Link:
    """Recomputes the window-dependent part of the state for changed inputs."""

    def __init__(self, root, k, fo):
        self.d = np.load(root / "data" / f"link_{k}.npz", allow_pickle=True)
        self.fz = np.load(root / "detectors" / f"link_{k}_features.npz")
        Xte = self.d["X_test"].astype(np.float32)
        self.det = MambaOnlyModel(n_features=Xte.shape[2], n_classes=3)
        self.det.load_state_dict(torch.load(root / "detectors" / f"link_{k}_mamba.pt", map_location="cpu",
                                            weights_only=True))
        self.det.to(DEV).eval()
        _, emb_tr = embed(self.det, self.d["X_train"].astype(np.float32))
        self.pca = PCA(n_components=16, random_state=DET_SEED).fit(emb_tr)
        Xm = Xte.mean(axis=1)
        self.cols = {}
        for slot, name in ((0, "flow_packets_per_s"), (1, "flow_duration"), (3, "avg_pkt_size")):
            if name in fo:
                j = fo.index(name); self.cols[slot] = (j, Xm[:, j].min(), Xm[:, j].max())
        self.sd = self.d["X_train"].reshape(-1, Xte.shape[2]).std(axis=0).astype(np.float32)

    def states(self, Xp, base):
        soft, emb = embed(self.det, Xp)
        S = base.copy()
        Xm = Xp.mean(axis=1)
        for slot, (j, mn, mx) in self.cols.items():
            S[:, slot] = (Xm[:, j] - mn) / (mx - mn + 1e-8)
        pred = soft.argmax(1)
        S[:, 4] = (pred != 2); S[:, 5] = pred / 2.0; S[:, 6] = soft.max(1)
        S[:, 8:24] = self.pca.transform(emb)
        return S


def rule_actions(eng, Xm, fi):
    acts = []
    for fv in Xm[:, fi]:
        a, _ = eng.infer(fv)
        acts.append(-1 if a is None else int(a))
    return np.array(acts)


def main():
    root = Path(sys.argv[1])
    fo = json.load(open(root / "data" / "manifest.json"))["feature_order"]
    B.USE_RLS = True
    seeds = sorted(int(p.name.split("_")[1]) for p in root.glob("seed_*") if (p / "evaluation_test.json").exists())
    links = [Link(root, k, fo) for k in range(5)]
    res = {"root": root.name, "seeds": seeds, "eps": EPS, "per_seed": {}, "checks": {}}
    keys = [f"policy_same_{e}" for e in EPS] + [f"rule_same_{e}" for e in EPS] + [f"fidelity_{e}" for e in EPS] + \
           ["fidelity_clean", "cf_n", "cf_policy_changed", "cf_policy_follows_rule",
            "cf_faithful_n", "cf_faithful_policy_follows_rule"]
    pooled = {k: [] for k in keys}
    max_state_err, max_pca_err = 0.0, 0.0
    for s in seeds:
        sd = root / f"seed_{s}"
        envs, engines = [], []
        for k in range(5):
            L = links[k]
            pkg = json.load(open(sd / "afras_fl" / B.LINK_NAMES[k] / "phase7_deployed.json"))
            engines.append(B.FuzzyInferenceEngine(pkg["rules"], pkg["membership_params"], pkg["feature_names"]))
            envs.append(B.SDNEnvironmentB(X_windows=L.d["X_test"], y_windows=L.d["y_test"],
                                          mamba_softmax=L.fz["soft_test"], mamba_embed_pca=L.fz["pca_test"],
                                          link_idx=k, feature_order=fo, fuzzy_engine=None, use_mosar=True,
                                          use_fuzzy_reward=False, max_steps=B.MAX_STEPS_PER_EPISODE))
        for e in envs:
            e.neighbor_envs = envs
        agents = []
        for k in range(5):
            ag = B.DQNAgent()
            ag.q_net.load_state_dict(torch.load(sd / "fuzzy_retrain" / B.LINK_NAMES[k] / "best_dqn.pt",
                                                weights_only=True, map_location=B.DEVICE))
            ag.q_net.to(DEV).eval(); agents.append(ag)
        dec = lockstep(envs, agents, s)
        rows = []
        for k in range(5):
            L, eng, q = links[k], engines[k], agents[k].q_net
            idx, a0, S0 = dec[k]["idx"], dec[k]["a"], dec[k]["s"].astype(np.float32)
            X = L.d["X_test"][idx].astype(np.float32)
            fi = [fo.index(f) for f in eng.feature_names]
            # sanity: unchanged inputs must reproduce the recorded states and actions
            S_re = L.states(X, S0)
            max_state_err = max(max_state_err, float(np.abs(S_re - S0).max()))
            max_pca_err = max(max_pca_err, float(np.abs(S_re[:, 8:24] - L.fz["pca_test"][idx]).max()))
            r0 = rule_actions(eng, X.mean(axis=1), fi)
            row = {"link": B.LINK_NAMES[k], "n": int(len(idx)),
                   "policy_reproduced": float((policy(q, S_re) == a0).mean()),
                   "fidelity_clean": float((r0 == a0).mean())}
            rng = np.random.default_rng(10_000 + 10 * s + k)
            for e in EPS:
                Xp = X + rng.standard_normal(X.shape).astype(np.float32) * (e * L.sd)
                a1 = policy(q, L.states(Xp, S0)); r1 = rule_actions(eng, Xp.mean(axis=1), fi)
                row[f"policy_same_{e}"] = float((a1 == a0).mean())
                row[f"rule_same_{e}"] = float((r1 == r0).mean())
                row[f"fidelity_{e}"] = float((r1 == a1).mean())
            # counterfactual: move the two rule features onto every pair of membership centres
            mp = eng.membership_params
            Xm = X.mean(axis=1)
            n = chg = fol = fn = ffol = 0
            for t1 in TERMS:
                for t2 in TERMS:
                    Xc = X.copy()
                    for j, t in zip(fi, (t1, t2)):
                        Xc[:, :, j] += (mp[fo[j]][t]["center"] - Xm[:, j])[:, None]
                    rc = rule_actions(eng, Xc.mean(axis=1), fi)
                    m = (rc != r0) & (rc >= 0)
                    if not m.any():
                        continue
                    ac = policy(q, L.states(Xc[m], S0[m]))
                    n += int(m.sum()); chg += int((ac != a0[m]).sum()); fol += int((ac == rc[m]).sum())
                    faith = (r0[m] == a0[m])
                    fn += int(faith.sum()); ffol += int(((ac == rc[m]) & faith).sum())
            row.update({"cf_n": n, "cf_policy_changed": chg / n if n else None,
                        "cf_policy_follows_rule": fol / n if n else None,
                        "cf_faithful_n": fn, "cf_faithful_policy_follows_rule": ffol / fn if fn else None})
            rows.append(row)
            for key in keys:
                if row.get(key) is not None:
                    w = row["cf_n"] if key.startswith("cf_policy") else (row["cf_faithful_n"]
                                                                        if key == "cf_faithful_policy_follows_rule"
                                                                        else row["n"])
                    if key in ("cf_n", "cf_faithful_n"):
                        pooled[key].append((row[key], 1))
                    else:
                        pooled[key].append((row[key], w))
            print(f"  seed {s} {row['link'][:14]:14s} reproduced={row['policy_reproduced']:.3f} "
                  f"policy_same@0.1={row['policy_same_0.1']:.3f} rule_same@0.1={row['rule_same_0.1']:.3f} "
                  f"cf_n={n} cf_changed={row['cf_policy_changed']} cf_follows={row['cf_policy_follows_rule']}",
                  flush=True)
        res["per_seed"][s] = rows
    res["pooled"] = {k: (float(sum(v for v, _ in xs)) if k in ("cf_n", "cf_faithful_n")
                         else float(sum(v * w for v, w in xs) / max(sum(w for _, w in xs), 1)))
                     for k, xs in pooled.items() if xs}
    res["pooled"]["policy_reproduced_min"] = min(r["policy_reproduced"] for rs in res["per_seed"].values() for r in rs)
    res["checks"] = {"max_abs_state_error": max_state_err, "max_abs_pca_error": max_pca_err}
    json.dump(res, open(root / "stability.json", "w"), indent=1)
    print("pooled:", json.dumps(res["pooled"], indent=1))
    print("checks:", res["checks"])
    print(f"wrote {root / 'stability.json'}")


if __name__ == "__main__":
    main()
