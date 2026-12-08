# -*- coding: utf-8 -*-
"""
Decision-level fidelity of the fuzzy rule base (assessment points M11 / G10).

For every TEST window of every link and seed of a ground-truth re-evaluation
root (experiments/reeval_diad or experiments/reeval_cic) this script records
  * the action of the B4 policy (same lock-step evaluation pass as evaluate.py),
  * the action recommended by the link's deployed rule base (strongest rule,
    product t-norm times rule confidence, as in FuzzyInferenceEngine.infer),
  * the detector's action and the ground-truth optimal action,
and reports per-decision agreement, i.e. how often the rule that "explains" a
window recommends the action the policy actually took (fidelity), plus how
often the rules are right against ground truth.

  python scripts/reeval_diad/fidelity.py experiments/reeval_diad
Writes <root>/fidelity.json.
"""
import json, sys
from pathlib import Path
import numpy as np
import torch

TRAIN_DIR = Path(__file__).resolve().parents[1] / "training"
sys.path.insert(0, str(TRAIN_DIR)); sys.path.insert(0, str(TRAIN_DIR.parent / "data"))
import train_rl_multiagent_StrategyB as B          # noqa: E402

FIRE = 0.1   # a rule "fires" if its strength (membership product x confidence) exceeds this


def optimal(y):          # High(0)->BLOCK(2), Medium(1)->RATE_LIMIT(1), Low(2)->ALLOW(0)
    return 2 - np.asarray(y)


def lockstep_actions(envs, agents, seed):
    """evaluate_on_test.run_full_pass, but also returns the window index of each decision."""
    rng = np.random.default_rng(seed)
    orders = [rng.permutation(e.n_windows) for e in envs]
    out = [{"idx": [], "a": []} for _ in envs]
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
                nxt, _, d, _ = e.step(act, q_values=q)
                out[i]["idx"].append(int(idx)); out[i]["a"].append(int(act))
                states[i], done[i] = nxt, d
    return [{k: np.asarray(v) for k, v in r.items()} for r in out]


def rule_actions(engine, X):
    Xm = X.mean(axis=1)
    fi = [FEATURE_ORDER.index(f) for f in engine.feature_names]
    acts, strength = [], []
    for fv in Xm[:, fi]:
        a, s = engine.infer(fv)
        acts.append(-1 if a is None else int(a)); strength.append(s)
    return np.array(acts), np.array(strength)


def main():
    global FEATURE_ORDER
    root = Path(sys.argv[1])
    FEATURE_ORDER = json.load(open(root / "data" / "manifest.json"))["feature_order"]
    B.USE_RLS = True
    seeds = sorted(int(p.name.split("_")[1]) for p in root.glob("seed_*") if (p / "evaluation_test.json").exists())
    res = {"root": root.name, "seeds": seeds, "fire_threshold": FIRE, "per_seed": {}}
    pooled = {k: [] for k in ("fired", "rule_eq_dqn", "rule_eq_opt", "dqn_eq_opt", "rule_eq_det", "n_distinct_rule_actions")}
    for s in seeds:
        sd = root / f"seed_{s}"
        envs, engines, data = [], [], []
        for k in range(5):
            d = np.load(root / "data" / f"link_{k}.npz", allow_pickle=True)
            fz = np.load(root / "detectors" / f"link_{k}_features.npz")
            pkg = json.load(open(sd / "afras_fl" / B.LINK_NAMES[k] / "phase7_deployed.json"))
            eng = B.FuzzyInferenceEngine(pkg["rules"], pkg["membership_params"], pkg["feature_names"])
            env = B.SDNEnvironmentB(X_windows=d["X_test"], y_windows=d["y_test"], mamba_softmax=fz["soft_test"],
                                    mamba_embed_pca=fz["pca_test"], link_idx=k, feature_order=FEATURE_ORDER,
                                    fuzzy_engine=None, use_mosar=True, use_fuzzy_reward=False,
                                    max_steps=B.MAX_STEPS_PER_EPISODE)
            envs.append(env); engines.append(eng)
            data.append((d["X_test"], d["y_test"].astype(int), fz["soft_test"].argmax(1)))
        for e in envs:
            e.neighbor_envs = envs
        agents = []
        for k in range(5):
            ag = B.DQNAgent()
            ag.q_net.load_state_dict(torch.load(sd / "fuzzy_retrain" / B.LINK_NAMES[k] / "best_dqn.pt",
                                                weights_only=True, map_location=B.DEVICE))
            agents.append(ag)
        dec = lockstep_actions(envs, agents, s)
        links = []
        for k in range(5):
            X, y, pm = data[k]
            ra, rs = rule_actions(engines[k], X)
            idx, a = dec[k]["idx"], dec[k]["a"]
            ra, rs, y_, pm_ = ra[idx], rs[idx], y[idx], pm[idx]
            fired = rs > FIRE
            row = {"link": B.LINK_NAMES[k], "n": int(len(idx)), "fired": float(fired.mean()),
                   "rule_eq_dqn": float((ra[fired] == a[fired]).mean()) if fired.any() else None,
                   "rule_eq_opt": float((ra[fired] == optimal(y_)[fired]).mean()) if fired.any() else None,
                   "dqn_eq_opt": float((a == optimal(y_)).mean()),
                   "rule_eq_det": float((ra[fired] == optimal(pm_)[fired]).mean()) if fired.any() else None,
                   "n_distinct_rule_actions": int(len(set(ra[fired].tolist()))),
                   "confusion_rule_x_dqn": [[int(((ra == i) & (a == j) & fired).sum()) for j in range(3)] for i in range(3)]}
            links.append(row)
            for key in pooled:
                if row[key] is not None:
                    pooled[key].append((row[key], row["n"]))
        res["per_seed"][s] = links
        print(f"seed {s}: " + "  ".join(f"{r['link'][:9]} fired={r['fired']:.2f} rule=dqn={r['rule_eq_dqn']:.3f} "
                                       f"rule=gt={r['rule_eq_opt']:.3f}" for r in links), flush=True)
    res["pooled_window_weighted"] = {k: float(sum(v * n for v, n in xs) / sum(n for _, n in xs)) for k, xs in pooled.items() if xs}
    json.dump(res, open(root / "fidelity.json", "w"), indent=1)
    print("pooled:", json.dumps(res["pooled_window_weighted"]))


if __name__ == "__main__":
    main()
