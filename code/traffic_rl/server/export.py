"""Write static JSON for the web dashboard so it also works without the Python backend."""
import base64
import json
import shutil

import numpy as np
import pandas as pd
import shap

from ..evaluation.evaluate import N_LOCAL, RESULTS, ROOT
from ..xai.explain import LANE_CAPACITY
from ..env.traffic_env import WAIT_NORM
from ..env.scenarios import SCENARIOS
from .api import controller, env, load_results, network_meta, simulate

WEB_DATA = ROOT / "web" / "public" / "data"


def export_all(seconds=600, seed=3000):
    WEB_DATA.mkdir(parents=True, exist_ok=True)
    (WEB_DATA / "meta.json").write_text(json.dumps(network_meta()))
    (WEB_DATA / "results.json").write_text(json.dumps(load_results()))
    sims = WEB_DATA / "sims"
    sims.mkdir(exist_ok=True)
    for method in ("MAPPO", "IDQN", "Actuated", "Fixed-time"):
        for sc in SCENARIOS:
            print(f"exporting {method} / {sc}")
            d = simulate(method, sc, seed, seconds, explain_switches=method in ("MAPPO", "IDQN"))
            (sims / f"{method}_{sc}.json").write_text(json.dumps(d, separators=(",", ":")))
    export_policies()
    figs = WEB_DATA / "figures"
    figs.mkdir(exist_ok=True)
    for p in list((RESULTS / "figures").glob("*.png")) + list((RESULTS / "xai").glob("*.png")):
        shutil.copy(p, figs / p.name)
    print(f"static data written to {WEB_DATA}")


def _b64(t):
    return base64.b64encode(t.detach().cpu().numpy().astype("<f4").tobytes()).decode()


def _layers(seq):
    return [{"in": m.in_features, "out": m.out_features, "w": _b64(m.weight), "b": _b64(m.bias)}
            for m in seq if hasattr(m, "weight")]


def export_policies():
    """Trained weights + SHAP background as JSON, so the website's what-if lab runs the policy in the browser."""
    out = WEB_DATA / "policies"
    out.mkdir(exist_ok=True)
    e = env()
    for method in ("IDQN", "MAPPO", "MAPPO-noComm"):
        ctrl = controller(method)
        inner = getattr(ctrl, "ctrl", ctrl)
        if hasattr(inner, "actor"):  # MAPPO: one shared actor, input = obs + one-hot agent id, tanh, softmax
            spec = {"kind": "softmax", "act": "tanh", "onehot": True, "nets": {"shared": _layers(inner.actor)}}
        else:  # IDQN: one Q-network per junction, relu, raw Q-values
            spec = {"kind": "q", "act": "relu", "onehot": False,
                    "nets": {a: _layers(ag.q) for a, ag in inner.agents.items()}}
        src = RESULTS / "xai" / f"decisions_{method}.csv"
        if not src.exists():  # no XAI run for this method (MAPPO-noComm): borrow MAPPO's logged states
            src = RESULTS / "xai" / "decisions_MAPPO.csv"
        X = pd.read_csv(src)[e.feature_names].to_numpy(np.float32)
        X = X[np.random.default_rng(0).choice(len(X), min(300, len(X)), replace=False)]
        bg = shap.kmeans(X, min(15, len(X)))  # same background the backend's KernelExplainer uses
        spec.update({"method": method, "agents": e.agent_ids, "n_inputs": N_LOCAL if hasattr(ctrl, "ctrl") else e.obs_dim,
                     "feature_names": e.feature_names, "lane_capacity": LANE_CAPACITY, "wait_norm": WAIT_NORM,
                     "background": {"data": np.round(bg.data, 4).tolist(), "weights": np.round(bg.weights, 4).tolist()}})
        (out / f"{method}.json").write_text(json.dumps(spec, separators=(",", ":")))
        print(f"policy {method} exported")
