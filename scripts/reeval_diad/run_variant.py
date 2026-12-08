# -*- coding: utf-8 -*-
"""
Matched B4 controls for the ground-truth re-evaluations (assessment points
G07, M06, M05/G08, G11).

Every variant starts from the SAME point: the seed's B3 (FedProx) models
(best_dqn.pt per link, epsilon replayed as in train_agents.py), and retrains
phase B4 for the same number of rounds, then evaluates on the TEST split
exactly as evaluate.py. Only the B4 reward / rule base differs:

  rules      matched baseline: lambda*R_fuzzy with the deployed rule base (= B4)
  nofuzzy    lambda = 0 (MOSAR only)                      [ablation cell (b)]
  shuffled   rule consequents replaced by a random other action (seeded)
  pbrs       lambda_PBRS * (gamma*Phi(s') - Phi(s)) instead of R_fuzzy  [cell (f)]
  scalar     scalar reward (+1 / -0.5) instead of MOSAR, lambda = mu = 0 [cell (a), B4 only]
  noL9       rule base re-mined WITHOUT the L9 consequent-diversity step
  link_only  lambda = 0, neighbour term active (mu = 0.10)  [cell (c)]
  full       lambda*R_fuzzy + mu*R_link with the neighbour term active [cell (e)]
  random     random rule base of the same size: every antecedent term and every
             consequent drawn at random (seeded), confidences kept     [assessment U3]
  lookup     the deployed rules as a crisp, non-fuzzy lookup table: a term matches
             when it is the nearest membership centre (0/1 instead of a Gaussian
             degree), strength = confidence                          [assessment U3, L12]

  python scripts/reeval_diad/run_variant.py --root experiments/reeval_diad --seed 42 --variant nofuzzy
Writes <root>/seed_<s>/variants/<variant>/{fuzzy_retrain/, evaluation_test.json}.
"""
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import train_agents as TA                          # noqa: E402  (also puts training/ on sys.path)
B = TA.B
import evaluate_on_test as E                       # noqa: E402

VARIANTS = ["rules", "nofuzzy", "shuffled", "pbrs", "scalar", "noL9", "link_only", "full", "random", "lookup"]
TERMS = ("Low", "Medium", "High")


class CrispEngine(B.FuzzyInferenceEngine):
    """Same rules and interface as FuzzyInferenceEngine, but an antecedent term holds
    (degree 1) only when it is the membership centre nearest to the feature value,
    otherwise 0. Firing strength = rule confidence when all antecedents hold.
    Ties between rules are broken as in the fuzzy engine (first rule wins)."""

    def _nearest_term(self, fname, x):
        mp = self.membership_params[fname]
        return min((t for t in mp if t != "range"), key=lambda t: abs(x - mp[t]["center"]))

    def infer(self, feature_values):
        if not self.rules or not self.membership_params:
            return None, 0.0
        near = {}
        for j, fname in enumerate(self.feature_names):
            if fname in self.membership_params and j < len(feature_values):
                near[fname] = self._nearest_term(fname, feature_values[j])
        best_action, best_strength = None, 0.0
        for rule in self.rules:
            ok = all(near.get(fname) == term for fname, term in rule["antecedents"])
            strength = rule.get("confidence", 0.5) if ok else 0.0
            if strength > best_strength:
                best_strength, best_action = strength, rule.get("consequent_action", None)
        return best_action, float(best_strength)


def log(m):
    print(m, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--variant", required=True, choices=VARIANTS)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    root = Path(a.root); sd = root / f"seed_{a.seed}"
    out = sd / "variants" / a.variant; out.mkdir(parents=True, exist_ok=True)
    if (out / "evaluation_test.json").exists():
        log(f"  {a.variant} seed {a.seed}: already evaluated -> skipped"); return
    manifest = json.load(open(root / "data" / "manifest.json"))
    TA.FEATURE_ORDER = manifest["feature_order"]
    TA.set_seed(a.seed)
    B.USE_RLS = True
    B.USE_PBRS = a.variant == "pbrs"
    B.SCALAR_REWARD = a.variant == "scalar"
    B.ACTIVE_NEIGHBOR = a.variant in ("link_only", "full")
    B.LAMBDA_FUZZY = 0.0 if a.variant in ("nofuzzy", "scalar", "link_only") else 0.25
    B.MU_LINK = 0.0 if a.variant == "scalar" else 0.10
    B.LAMBDA_PBRS = 0.25
    B.AFRAS_L9_DIVERSITY = a.variant != "noL9"
    if a.smoke:
        B.MAX_STEPS_PER_EPISODE = 200
    rounds = 2 if a.smoke else B.FL_ROUNDS
    local_eps = 1 if a.smoke else B.LOCAL_EPISODES_PER_ROUND
    log(f"#### variant={a.variant} seed={a.seed} root={root.name}  lambda={B.LAMBDA_FUZZY} mu={B.MU_LINK} "
        f"neighbour={B.ACTIVE_NEIGHBOR} pbrs={B.USE_PBRS} scalar={B.SCALAR_REWARD} L9={B.AFRAS_L9_DIVERSITY}")

    rng = np.random.default_rng(1000 + a.seed)
    envs, rule_log = [], {}
    for k in range(5):
        d = np.load(root / "data" / f"link_{k}.npz", allow_pickle=True)
        fz = np.load(root / "detectors" / f"link_{k}_features.npz")
        afras = sd / ("afras_fl_noL9" if a.variant == "noL9" else "afras_fl") / B.LINK_NAMES[k]
        eng = TA.mine_rules(k, d["X_train"], d["y_train"], afras)     # loads the cached B0 rules
        if a.variant == "shuffled":
            for r in eng.rules:
                r["consequent_action"] = int(rng.choice([x for x in (0, 1, 2) if x != r["consequent_action"]]))
                r["consequent"] = B.ACTION_NAMES[r["consequent_action"]]
        elif a.variant == "random":
            rr = np.random.default_rng(2000 + 10 * a.seed + k)
            for r in eng.rules:
                r["antecedents"] = [(fname, str(rr.choice(TERMS))) for fname, _ in r["antecedents"]]
                r["consequent_action"] = int(rr.integers(0, 3))
                r["consequent"] = B.ACTION_NAMES[r["consequent_action"]]
        elif a.variant == "lookup":
            eng.__class__ = CrispEngine
        rule_log[B.LINK_NAMES[k]] = [(r["antecedents"], r["consequent"], round(float(r.get("confidence", 0)), 3))
                                     for r in eng.rules]
        env = B.SDNEnvironmentB(X_windows=d["X_train"], y_windows=d["y_train"],
                                mamba_softmax=fz["soft_train"], mamba_embed_pca=fz["pca_train"],
                                link_idx=k, feature_order=TA.FEATURE_ORDER, fuzzy_engine=eng,
                                use_mosar=True, use_fuzzy_reward=False, max_steps=B.MAX_STEPS_PER_EPISODE)
        envs.append(env)
    for e in envs:
        e.neighbor_envs = envs
    json.dump(rule_log, open(out / "rules_used.json", "w"), indent=1)

    # common starting point: B3 models, epsilon after B1+B2+B3
    agents = [B.DQNAgent() for _ in range(5)]
    for i, ag in enumerate(agents):
        ag.q_net.load_state_dict(torch.load(sd / "mosar_fedprox" / B.LINK_NAMES[i] / "best_dqn.pt",
                                            weights_only=True, map_location=B.DEVICE))
        ag.target_net.load_state_dict(ag.q_net.state_dict())
    B._replay_epsilon_decay(agents, (4 if a.smoke else B.INDEPENDENT_EPISODES) + 2 * rounds)
    t0 = time.time()
    B.train_fuzzy_augmented(agents, envs, rounds, local_eps, phase_dir=out / "fuzzy_retrain")
    log(f"  B4 variant {a.variant} trained ({time.time()-t0:.0f}s)")

    # evaluate exactly as evaluate.py (TEST split, ground truth, lock-step full pass)
    B.ACTIVE_NEIGHBOR = False
    tenvs = []
    for k in range(5):
        d = np.load(root / "data" / f"link_{k}.npz", allow_pickle=True)
        fz = np.load(root / "detectors" / f"link_{k}_features.npz")
        env = B.SDNEnvironmentB(X_windows=d["X_test"], y_windows=d["y_test"], mamba_softmax=fz["soft_test"],
                                mamba_embed_pca=fz["pca_test"], link_idx=k, feature_order=TA.FEATURE_ORDER,
                                fuzzy_engine=None, use_mosar=True, use_fuzzy_reward=False,
                                max_steps=B.MAX_STEPS_PER_EPISODE)
        env._y_true = d["y_test"].astype(np.int64); env._y_mamba = fz["soft_test"].argmax(1).astype(np.int64)
        tenvs.append(env)
    for e in tenvs:
        e.neighbor_envs = tenvs
    ev = []
    for k in range(5):
        ag = B.DQNAgent()
        ag.q_net.load_state_dict(torch.load(out / "fuzzy_retrain" / B.LINK_NAMES[k] / "best_dqn.pt",
                                            weights_only=True, map_location=B.DEVICE))
        ag.target_net.load_state_dict(ag.q_net.state_dict()); ev.append(ag)
    summ = E.summarise_full_pass(E.run_full_pass(tenvs, ev, seed=a.seed))
    p = summ["pooled"]["dqn"]
    log(f"  {a.variant:10s} macro-recall={p['macro_recall']:.4f} BA_bin={p['balanced_acc_binary']:.4f} "
        f"FPR={p['fpr_binary']:.4f} FNR={p['fnr_binary']:.4f} agree(detector)={summ['pooled']['agreement_with_mamba']:.3f}")
    json.dump({"seed": a.seed, "variant": a.variant, "split": "test", "B4": summ,
               "config": {"lambda": B.LAMBDA_FUZZY, "mu": B.MU_LINK, "neighbour": a.variant in ("link_only", "full"),
                          "pbrs": B.USE_PBRS, "scalar": B.SCALAR_REWARD, "l9": B.AFRAS_L9_DIVERSITY}},
              open(out / "evaluation_test.json", "w"), indent=1)


if __name__ == "__main__":
    main()
