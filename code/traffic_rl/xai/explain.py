"""Explainable AI for the learned signal controllers.

XAI method 1 - SHAP (KernelExplainer, model agnostic)
    Shapley values tell how much each input feature pushed the probability (MAPPO) or the
    Q-value (IDQN) of the action the agent actually chose, relative to an average state.
    Local: one decision. Global: mean |SHAP| over many logged decisions.

XAI method 2 - Decision-tree surrogate (policy distillation)
    A shallow tree is trained to imitate the neural policy on logged states. Its IF-THEN
    rules are a readable approximation of the policy; *fidelity* (agreement with the real
    policy on held-out states) says how far the rules can be trusted.

XAI method 3 - Counterfactual explanations
    "What is the smallest change of one traffic feature that would have changed the decision?"

Plus: natural-language explanation of every decision, comparison with the decision the
actuated baseline would take at the same moment, and phase-flipping (failure mode) analysis.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

from ..agents.baselines import Actuated
from ..env.scenarios import SCENARIOS
from ..env.traffic_env import TrafficEnv, WAIT_NORM
from ..evaluation.evaluate import N_LOCAL, RESULTS, load_controller

OUT = RESULTS / "xai"
PHASES = ["NS_through", "NS_left", "EW_through", "EW_left"]
LANE_CAPACITY = 17.9  # vehicles that fit on one 134 m lane (length / (5 m car + 2.5 m gap))


# ----------------------------------------------------------------------------- policy access
def policy_fn(ctrl, agent):
    """Return f(X) -> per-action scores (probabilities for MAPPO, Q-values for IDQN) on FULL observations."""
    inner = getattr(ctrl, "ctrl", ctrl)
    local = hasattr(ctrl, "ctrl")  # LocalView: model only sees the first N_LOCAL features
    def f(X):
        X = np.asarray(X, np.float32)
        X = X[:, :N_LOCAL] if local else X
        return inner.action_probs(agent, X) if hasattr(inner, "action_probs") else inner.q_values(agent, X)
    return f


def feature_names_for(ctrl, env):
    return env.feature_names[:N_LOCAL] if hasattr(ctrl, "ctrl") else env.feature_names


def describe(feature, value):
    """Turn a normalised feature value into words a traffic engineer understands."""
    if feature.startswith("queue_"):
        return f"{feature[6:]} queue ≈ {value * LANE_CAPACITY:.0f} veh/lane"
    if feature.startswith("nbr_queue_"):
        return f"{feature[10:]} neighbour queue ≈ {value * LANE_CAPACITY:.0f} veh/lane"
    if feature.startswith("wait_"):
        return f"{feature[5:]} avg wait ≈ {value * WAIT_NORM:.0f} s"
    if feature == "elapsed_green":
        return f"green running for ≈ {value * 60:.0f} s"
    if feature == "can_switch":
        return "minimum green satisfied" if value > 0.5 else "minimum green NOT yet satisfied"
    if feature.startswith("phase_"):
        return f"current phase {'is' if value > 0.5 else 'is not'} {feature[6:]}"
    return f"{feature}={value:.2f}"


# ----------------------------------------------------------------------------- data collection
def collect(method, scenarios=("peak",), seed=2000, seconds=3600):
    """Run the trained controller and log every decision (state, action, actuated action)."""
    env = TrafficEnv(comm=True, episode_seconds=seconds)
    ctrl = load_controller(method, env)
    act_ref = Actuated(env)
    rows = []
    for sc in scenarios:
        obs = env.reset(scenario=sc, seed=seed)
        done = False
        while not done:
            actions = ctrl.act(obs)
            ref = act_ref.act(obs)
            for a in env.agent_ids:
                rows.append({"scenario": sc, "t": env.sumo_env.sim_step, "agent": a, "action": actions[a],
                             "phase_before": env.sumo_env.traffic_signals[a].green_phase,
                             "actuated_action": ref[a], **dict(zip(env.feature_names, map(float, obs[a])))})
            obs, _, done, _ = env.step(actions)
        env.episode_metrics()
    return env, ctrl, pd.DataFrame(rows)


# ----------------------------------------------------------------------------- XAI 1: SHAP
class ShapExplainer:
    def __init__(self, ctrl, env, background):
        self.ctrl, self.env = ctrl, env
        self.names = env.feature_names
        self.bg = shap.kmeans(background, 15)
        self._cache = {}

    def explain(self, agent, x, action=None, nsamples=300):
        f = policy_fn(self.ctrl, agent)
        if action is None:
            action = int(np.argmax(f(x[None])[0]))
        if agent not in self._cache:
            self._cache[agent] = shap.KernelExplainer(f, self.bg, silent=True)
        sv = self._cache[agent].shap_values(x[None], nsamples=nsamples, silent=True)
        sv = np.asarray(sv)
        vals = sv[0, :, action] if sv.ndim == 3 else np.asarray(sv[action])[0]  # handle both shap layouts
        return action, vals


def shap_global(df, ctrl, env, method, n=120):
    X = df[env.feature_names].to_numpy(np.float32)
    ex = ShapExplainer(ctrl, env, X[np.random.default_rng(0).choice(len(X), 300, replace=False)])
    idx = np.random.default_rng(1).choice(len(df), n, replace=False)
    S = np.zeros((n, len(env.feature_names)))
    for k, i in enumerate(idx):
        r = df.iloc[i]
        _, S[k] = ex.explain(r.agent, X[i], int(r.action), nsamples=200)
    imp = pd.Series(np.abs(S).mean(0), index=env.feature_names).sort_values()
    used = imp[imp > 1e-9]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(used.index, used.values, color="#2563eb")
    ax.set_xlabel("mean |SHAP value|  (impact on the chosen action)")
    ax.set_title(f"Global feature importance (SHAP) - {method}")
    fig.tight_layout(); fig.savefig(OUT / f"shap_global_{method}.png", dpi=150); plt.close(fig)
    imp.sort_values(ascending=False).to_csv(OUT / f"shap_global_{method}.csv", header=["mean_abs_shap"])
    return ex, imp.sort_values(ascending=False)


def plot_local(names, vals, x, title, path):
    order = np.argsort(np.abs(vals))[::-1][:8][::-1]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh([f"{names[i]} = {x[i]:.2f}" for i in order], vals[order],
            color=["#16a34a" if vals[i] > 0 else "#dc2626" for i in order])
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("SHAP value (green = supports the chosen action, red = against)")
    ax.set_title(title, fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


# ----------------------------------------------------------------------------- XAI 2: surrogate tree
def surrogate(df, env, method, depth=4):
    names = env.feature_names
    X, y = df[names].to_numpy(), df["action"].to_numpy()
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0, stratify=None)
    tree = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=20, random_state=0).fit(Xtr, ytr)
    fidelity = float((tree.predict(Xte) == yte).mean())
    by_depth = {}
    for d in (1, 2, 3, 4, 5, 6, 8):
        t = DecisionTreeClassifier(max_depth=d, min_samples_leaf=20, random_state=0).fit(Xtr, ytr)
        by_depth[d] = float((t.predict(Xte) == yte).mean())
    classes = [PHASES[c] for c in tree.classes_]
    rules = export_text(tree, feature_names=list(names), class_names=classes)
    (OUT / f"surrogate_rules_{method}.txt").write_text(
        f"Decision-tree surrogate of {method} (depth {depth})\nFidelity on held-out decisions: {fidelity:.1%}\n\n{rules}")
    fig, ax = plt.subplots(figsize=(22, 9))
    plot_tree(tree, feature_names=names, class_names=classes, filled=True, rounded=True, fontsize=7, ax=ax,
              impurity=False, proportion=True)
    ax.set_title(f"Surrogate decision tree of {method} (fidelity {fidelity:.1%})")
    fig.tight_layout(); fig.savefig(OUT / f"surrogate_tree_{method}.png", dpi=130); plt.close(fig)
    return tree, fidelity, by_depth


# ----------------------------------------------------------------------------- XAI 3: counterfactuals
def counterfactual(ctrl, agent, x, names, action):
    """Smallest single-feature change (among traffic features) that changes the decision."""
    f = policy_fn(ctrl, agent)
    best = None
    for j, nm in enumerate(names):
        if not (nm.startswith("queue_") or nm.startswith("wait_") or nm.startswith("nbr_queue_")):
            continue
        for v in np.linspace(0, 1, 41):
            x2 = x.copy(); x2[j] = v
            new = int(np.argmax(f(x2[None])[0]))
            if new != action and (best is None or abs(v - x[j]) < best["delta"]):
                best = {"feature": nm, "from": float(x[j]), "to": float(v), "delta": float(abs(v - x[j])), "new_action": PHASES[new]}
    if best:
        best["text"] = (f"If {describe(best['feature'], best['from'])} had instead been "
                        f"{describe(best['feature'], best['to']).split('≈')[-1].strip()}, the agent would have chosen "
                        f"{best['new_action']} instead of {PHASES[action]}.")
    return best


# ----------------------------------------------------------------------------- natural language
def explain_decision(ctrl, env, ex, agent, x, phase_before=None):
    names = env.feature_names
    f = policy_fn(ctrl, agent)
    scores = f(x[None])[0]
    action = int(np.argmax(scores))
    _, vals = ex.explain(agent, x, action)
    top = np.argsort(-vals)[:3]
    reasons = [describe(names[i], x[i]) for i in top if vals[i] > 0]
    against = [describe(names[i], x[i]) for i in np.argsort(vals)[:2] if vals[i] < 0]
    keep = phase_before is not None and action == phase_before
    verb = f"KEEP {PHASES[action]}" if keep else f"SWITCH to {PHASES[action]}"
    text = f"Intersection {agent}: {verb}, mainly because " + "; ".join(reasons or ["no single dominant factor"])
    if against:
        text += f". Factors arguing against it: {'; '.join(against)}"
    return {"agent": agent, "action": action, "action_name": PHASES[action], "keep": bool(keep),
            "scores": [float(s) for s in scores], "shap": {names[i]: float(vals[i]) for i in range(len(names))},
            "text": text + ".", "counterfactual": counterfactual(ctrl, agent, x, names, action)}


# ----------------------------------------------------------------------------- flip analysis
def flip_analysis(df):
    """Phase flipping = switching away and back within a short time - a known failure mode."""
    out = {}
    for a, g in df.sort_values("t").groupby("agent"):
        acts = g["action"].to_numpy()
        switches = int((acts[1:] != acts[:-1]).sum())
        flips = int(sum(1 for i in range(2, len(acts)) if acts[i] == acts[i - 2] != acts[i - 1]))
        out[a] = {"decisions": len(acts), "switch_requests": switches, "quick_flips": flips}
    return out


# ----------------------------------------------------------------------------- run everything
def run_all(scenario="peak", seed=2000):
    OUT.mkdir(parents=True, exist_ok=True)
    report = {}
    for method in ("MAPPO", "IDQN"):
        print(f"== {method}: collecting decisions on all scenarios")
        env, ctrl, df = collect(method, scenarios=SCENARIOS, seed=seed)
        df.to_csv(OUT / f"decisions_{method}.csv", index=False)
        print("   SHAP ...")
        ex, imp = shap_global(df, ctrl, env, method)
        print("   surrogate ...")
        _, fid, by_depth = surrogate(df, env, method)
        agree = float((df.action == df.actuated_action).mean())
        # local explanations of real decisions in the requested scenario: pick switches and keeps
        sub = df[df.scenario == scenario]
        switches = sub[sub.action != sub.phase_before].sample(3, random_state=0)
        keeps = sub[sub.action == sub.phase_before].sample(2, random_state=0)
        examples = []
        for k, (_, r) in enumerate(pd.concat([switches, keeps]).iterrows()):
            x = r[env.feature_names].to_numpy(np.float32)
            e = explain_decision(ctrl, env, ex, r.agent, x, int(r.phase_before))
            e.update(t=float(r.t), scenario=scenario, actuated_action=PHASES[int(r.actuated_action)])
            plot_local(env.feature_names, np.array(list(e["shap"].values())), x,
                       f"{method} t={r.t:.0f}s - {e['text'][:90]}...", OUT / f"shap_local_{method}_{k}.png")
            examples.append(e)
        report[method] = {"top_features": imp.head(6).round(4).to_dict(), "surrogate_fidelity": fid,
                          "fidelity_by_depth": by_depth, "agreement_with_actuated": agree,
                          "flip_analysis": flip_analysis(sub), "examples": examples}
        print(f"   fidelity={fid:.1%}  agreement with actuated={agree:.1%}")
    (OUT / "xai_report.json").write_text(json.dumps(report, indent=2))
    write_markdown(report)
    return report


def write_markdown(report):
    L = ["# XAI results\n"]
    for m, r in report.items():
        L += [f"## {m}\n", f"* Surrogate tree fidelity (depth 4): **{r['surrogate_fidelity']:.1%}**",
              f"* Fidelity by depth: " + ", ".join(f"d{d}: {v:.1%}" for d, v in r["fidelity_by_depth"].items()),
              f"* Agreement with actuated controller: **{r['agreement_with_actuated']:.1%}**",
              "* Top SHAP features: " + ", ".join(f"`{k}` ({v:.3f})" for k, v in r["top_features"].items()),
              "* Phase flipping (peak): " + ", ".join(f"J{a}: {v['quick_flips']} flips / {v['switch_requests']} switches"
                                                      for a, v in r["flip_analysis"].items()), "", "### Example decisions\n"]
        for e in r["examples"]:
            L.append(f"* **t={e['t']:.0f}s** - {e['text']} (actuated would choose {e['actuated_action']})")
            if e["counterfactual"]:
                L.append(f"  * Counterfactual: {e['counterfactual']['text']}")
        L.append("")
    (OUT / "xai_results.md").write_text("\n".join(L))


def demo(method="MAPPO", scenario="peak", seed=3000, steps=40):
    """Terminal demo: run the agents and print an explanation for every phase change."""
    env, ctrl, bgdf = collect(method, scenarios=(scenario,), seed=seed + 1, seconds=600)  # background states for SHAP
    env.T = env.sumo_env.sim_max_time = 3600
    ex = ShapExplainer(ctrl, env, bgdf[env.feature_names].to_numpy(np.float32))
    obs = env.reset(scenario=scenario, seed=seed)
    print(f"\n=== {method} controlling 4 intersections, scenario '{scenario}' ===\n")
    for _ in range(steps):
        before = {a: env.sumo_env.traffic_signals[a].green_phase for a in env.agent_ids}
        actions = ctrl.act(obs)
        t = env.sumo_env.sim_step
        for a in env.agent_ids:
            if actions[a] != before[a] and env.sumo_env.traffic_signals[a].time_since_last_phase_change >= 13:
                e = explain_decision(ctrl, env, ex, a, obs[a], before[a])
                print(f"[t={t:5.0f}s] {e['text']}")
                if e["counterfactual"]:
                    print(f"           what-if: {e['counterfactual']['text']}")
        obs, _, done, info = env.step(actions)
        if done:
            break
    print(f"\nstopped vehicles now: {info['system_total_stopped']}, mean wait: {info['system_mean_waiting_time']:.1f}s")
    env.close()
