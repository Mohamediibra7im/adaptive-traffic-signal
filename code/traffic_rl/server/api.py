"""FastAPI backend for the Next.js dashboard.

GET  /api/health                 -> {"ok": true}
GET  /api/meta                   -> network geometry, scenarios, methods, feature names
GET  /api/results                -> evaluation tables, training curves, convergence, XAI report
POST /api/simulate               -> run one live SUMO episode, return per-second frames + decisions + KPIs
POST /api/explain                -> SHAP + counterfactual + text for one decision (or a what-if state)
GET  /api/xai/{file}             -> XAI figures (png)
"""
import json
import math
import threading

import numpy as np
import pandas as pd
import sumolib
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from ..env.scenarios import NET_FILE, SCENARIOS
from ..env.traffic_env import TrafficEnv
from ..evaluation.evaluate import METHODS, RESULTS, load_controller
from ..xai.explain import PHASES, ShapExplainer, collect, explain_decision, policy_fn

app = FastAPI(title="Adaptive Traffic Signal Control API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
LOCK = threading.Lock()   # one SUMO simulation at a time
_env, _ctrls, _explainers = None, {}, {}


def env():
    global _env
    if _env is None:
        _env = TrafficEnv(comm=True, episode_seconds=900, record_vehicles=True)
    return _env


def controller(method):
    if method not in _ctrls:
        _ctrls[method] = load_controller(method, env())
    return _ctrls[method]


def explainer(method):
    if method not in _explainers:
        p = RESULTS / "xai" / f"decisions_{method}.csv"
        if p.exists():
            df = pd.read_csv(p)
        else:  # no XAI run yet: collect a short background sample
            _, _, df = collect(method, scenarios=("peak",), seed=300, seconds=600)
        X = df[env().feature_names].to_numpy(np.float32)
        X = X[np.random.default_rng(0).choice(len(X), min(300, len(X)), replace=False)]
        _explainers[method] = ShapExplainer(controller(method), env(), X)
    return _explainers[method]


def clean(o):
    """JSON-safe (NaN -> None, numpy -> python)."""
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if math.isnan(o) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    return o


# ----------------------------------------------------------------------------- core logic (also used by export.py)
def network_meta():
    net = sumolib.net.readNet(NET_FILE)
    lanes = []
    for e in net.getEdges():
        for ln in e.getLanes():
            lanes.append({"id": ln.getID(), "edge": e.getID(), "shape": [[round(x, 1), round(y, 1)] for x, y in ln.getShape()],
                          "width": ln.getWidth()})
    tls = {}
    for t in net.getTrafficLights():
        links = {}
        for inl, outl, idx in t.getConnections():
            links.setdefault(inl.getID(), []).append(idx)
        x, y = net.getNode(t.getID()).getCoord()
        tls[t.getID()] = {"x": x, "y": y, "lane_links": links}
    (x0, y0), (x1, y1) = net.getBBoxXY()
    e = env()
    if not hasattr(e, "meta"):
        e.reset(scenario="off_peak", seed=0)
        e.episode_metrics()
    return {"bbox": [x0, y0, x1, y1], "lanes": lanes, "tls": tls, "agents": e.agent_ids, "approaches": e.meta,
            "phases": PHASES, "feature_names": e.feature_names, "scenarios": SCENARIOS, "methods": METHODS}


def simulate(method, scenario, seed, seconds, explain_switches=False):
    e, ctrl = env(), controller(method)
    e.T = e.sumo_env.sim_max_time = seconds
    obs = e.reset(scenario=scenario, seed=seed)
    ctrl.reset()
    is_rl = method not in ("Fixed-time", "Actuated")
    decisions, series, done = [], [], False
    while not done:
        actions = ctrl.act(obs)
        t = e.sumo_env.sim_step
        for a in e.agent_ids:
            before = e.sumo_env.traffic_signals[a].green_phase
            d = {"t": t, "agent": a, "action": actions[a], "phase_before": before,
                 "obs": [round(float(v), 4) for v in obs[a]]}
            if is_rl:
                d["scores"] = [round(float(s), 4) for s in policy_fn(ctrl, a)(obs[a][None])[0]]
            if explain_switches and is_rl and actions[a] != before:
                d["explanation"] = explain_decision(ctrl, e, explainer(method), a, obs[a], before)
            decisions.append(d)
        obs, _, done, info = e.step(actions)
        series.append({"t": e.sumo_env.sim_step, "stopped": info["system_total_stopped"],
                       "mean_wait": round(float(info["system_mean_waiting_time"]), 2)})
    metrics = e.episode_metrics()
    return clean({"method": method, "scenario": scenario, "seed": seed, "seconds": seconds,
                  "frames": e.frames, "decisions": decisions, "series": series, "metrics": metrics})


def load_results():
    out = {}
    p = RESULTS / "eval_results.csv"
    if p.exists():
        df = pd.read_csv(p)
        out["eval"] = df.to_dict("records")
        out["summary"] = (df.groupby(["scenario", "method"]).mean(numeric_only=True).reset_index().to_dict("records"))
    curves = {}
    for name, f in (("IDQN", "train_idqn.csv"), ("MAPPO", "train_mappo.csv"), ("MAPPO-noComm", "train_mappo_nocomm.csv")):
        if (RESULTS / f).exists():
            d = pd.read_csv(RESULTS / f)
            curves[name] = d[["episode", "scenario", "cumulative_reward", "avg_waiting_time", "avg_travel_time", "throughput"]].to_dict("records")
    out["training"] = curves
    if (RESULTS / "convergence.csv").exists():
        out["convergence"] = pd.read_csv(RESULTS / "convergence.csv", index_col=0).to_dict("index")
    if (RESULTS / "xai" / "xai_report.json").exists():
        out["xai"] = json.loads((RESULTS / "xai" / "xai_report.json").read_text())
    for m in ("MAPPO", "IDQN"):
        p = RESULTS / "xai" / f"surrogate_rules_{m}.txt"
        if p.exists():
            out.setdefault("rules", {})[m] = p.read_text()
        p = RESULTS / "xai" / f"shap_global_{m}.csv"
        if p.exists():
            out.setdefault("shap_global", {})[m] = pd.read_csv(p, index_col=0).iloc[:, 0].to_dict()
    return clean(out)


# ----------------------------------------------------------------------------- routes
class SimRequest(BaseModel):
    method: str = "MAPPO"
    scenario: str = "peak"
    seed: int = Field(7, ge=0, le=10_000)
    seconds: int = Field(600, ge=120, le=3600)
    explain: bool = True


class ExplainRequest(BaseModel):
    method: str = "MAPPO"
    agent: str = "1"
    obs: list[float]
    phase_before: int | None = None
    shap: bool = True


@app.get("/api/health")
def health():
    return {"ok": True}


@app.get("/api/meta")
def meta():
    with LOCK:
        return network_meta()


@app.get("/api/results")
def results():
    return load_results()


@app.post("/api/simulate")
def api_simulate(r: SimRequest):
    if r.method not in METHODS or r.scenario not in SCENARIOS:
        raise HTTPException(400, "unknown method or scenario")
    with LOCK:
        return simulate(r.method, r.scenario, r.seed, r.seconds, r.explain)


@app.post("/api/explain")
def api_explain(r: ExplainRequest):
    if r.method not in ("IDQN", "MAPPO", "MAPPO-noComm"):
        raise HTTPException(400, "explanations exist only for the learning agents")
    with LOCK:
        e = env()
        if r.agent not in e.agent_ids or len(r.obs) != e.obs_dim:
            raise HTTPException(400, f"agent must be one of {e.agent_ids} and obs must have {e.obs_dim} values")
        x = np.clip(np.asarray(r.obs, np.float32), 0, 1)
        ctrl = controller(r.method)
        if not r.shap:  # fast path for the what-if sliders
            scores = policy_fn(ctrl, r.agent)(x[None])[0]
            return clean({"action": int(np.argmax(scores)), "action_name": PHASES[int(np.argmax(scores))],
                          "scores": scores.tolist()})
        return clean(explain_decision(ctrl, e, explainer(r.method), r.agent, x, r.phase_before))


@app.get("/api/xai/{name}")
def xai_file(name: str):
    p = (RESULTS / "xai" / name).resolve()
    if p.parent != (RESULTS / "xai").resolve() or not p.exists() or p.suffix != ".png":
        raise HTTPException(404)
    return FileResponse(p)
