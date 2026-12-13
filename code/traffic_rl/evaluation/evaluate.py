"""Evaluation of every controller on every scenario with several random seeds.

Evaluation methods (all measured on the same SUMO runs):
  1. Average cumulative reward               (the RL objective itself)
  2. Average waiting time per vehicle  [s]   (main traffic KPI, from SUMO tripinfo)
  3. Average travel time per vehicle   [s]
  4. Throughput (vehicles that finished their trip)
  5. Average queue length (halted vehicles in the network)
  6. Phase switches per hour (stability / phase flipping)
  7. Execution time per decision (ms) - can it run in real time?
  8. Convergence analysis of the training curves (see plots.py)
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..agents.baselines import Actuated, FixedTime
from ..agents.dqn import IDQN
from ..agents.ppo import MAPPO
from ..env.scenarios import SCENARIOS
from ..env.traffic_env import TrafficEnv

ROOT = Path(__file__).resolve().parents[2]
MODELS, RESULTS = ROOT / "models", ROOT / "results"
N_LOCAL = 14  # features without neighbour communication

METHODS = ["Fixed-time", "Actuated", "IDQN", "MAPPO-noComm", "MAPPO"]


class LocalView:
    """Feeds only the local part of the observation to a controller trained without communication."""

    def __init__(self, ctrl):
        self.ctrl, self.name = ctrl, ctrl.name

    def reset(self):
        self.ctrl.reset()

    def act(self, obs):
        return self.ctrl.act({a: o[:N_LOCAL] for a, o in obs.items()})


def load_controller(name, env):
    """Build a controller for an env created with comm=True."""
    ids, A = env.agent_ids, env.n_actions
    if name == "Fixed-time":
        return FixedTime(env)
    if name == "Actuated":
        return Actuated(env)
    if name == "IDQN":
        return LocalView(IDQN(ids, N_LOCAL, A).load(MODELS / "idqn.pt"))
    if name == "MAPPO-noComm":
        c = MAPPO(ids, N_LOCAL, A).load(MODELS / "mappo_nocomm.pt")
        c.name = name
        return LocalView(c)
    if name == "MAPPO":
        return MAPPO(ids, env.obs_dim, A).load(MODELS / "mappo.pt")
    raise ValueError(name)


def run_episode(env, ctrl, scenario, seed, log_decisions=False):
    obs = env.reset(scenario=scenario, seed=seed)
    ctrl.reset()
    done, t_act, decisions = False, 0.0, []
    while not done:
        t0 = time.perf_counter()
        actions = ctrl.act(obs)
        t_act += time.perf_counter() - t0
        if log_decisions:
            for a in env.agent_ids:
                decisions.append({"t": env.sumo_env.sim_step, "agent": a, "action": actions[a],
                                  "phase_before": env.sumo_env.traffic_signals[a].green_phase,
                                  **dict(zip(env.feature_names, map(float, obs[a])))})
        obs, _, done, _ = env.step(actions)
    m = env.episode_metrics()
    m["ms_per_decision"] = 1000 * t_act / (env.steps * len(env.agent_ids))
    return (m, decisions) if log_decisions else m


def evaluate_all(seeds=(1000, 1001, 1002), methods=METHODS, scenarios=SCENARIOS, seconds=3600, log=print):
    env = TrafficEnv(comm=True, episode_seconds=seconds)
    rows = []
    for method in methods:
        ctrl = load_controller(method, env)
        for sc in scenarios:
            for seed in seeds:
                m = run_episode(env, ctrl, sc, seed)
                m["method"] = method
                rows.append(m)
                log(f"{method:13s} {sc:9s} seed={seed} wait={m['avg_waiting_time']:6.1f}s "
                    f"travel={m['avg_travel_time']:6.1f}s thr={m['throughput']}")
    df = pd.DataFrame(rows)
    RESULTS.mkdir(exist_ok=True)
    old = RESULTS / "eval_results.csv"
    if old.exists():  # keep previously evaluated methods, replace the re-evaluated ones
        prev = pd.read_csv(old)
        df = pd.concat([prev[~prev.method.isin(methods)], df], ignore_index=True)
    df.to_csv(old, index=False)
    summary_tables(df)
    return df


def summary_tables(df):
    kpis = ["avg_waiting_time", "avg_travel_time", "throughput", "avg_queue", "cumulative_reward",
            "switches_per_hour", "ms_per_decision"]
    g = df.groupby(["scenario", "method"])[kpis].agg(["mean", "std"])
    g.to_csv(RESULTS / "eval_summary.csv")
    # markdown table "mean ± std" per scenario, methods in a fixed order
    lines = []
    for sc in df.scenario.unique():
        lines += [f"\n### Scenario: {sc}\n",
                  "| Method | Avg wait (s) | Avg travel (s) | Throughput | Avg queue | Cum. reward | Switches/h |",
                  "|---|---|---|---|---|---|---|"]
        for method in [m for m in METHODS if m in df.method.unique()]:
            r = g.loc[(sc, method)]
            f = lambda k, d=1: f"{r[(k, 'mean')]:.{d}f} ± {r[(k, 'std')]:.{d}f}"
            lines.append(f"| {method} | {f('avg_waiting_time')} | {f('avg_travel_time')} | {f('throughput', 0)} | "
                         f"{f('avg_queue')} | {f('cumulative_reward', 0)} | {f('switches_per_hour', 0)} |")
    # overall improvement vs fixed time
    overall = df.groupby("method")[["avg_waiting_time", "avg_travel_time", "throughput"]].mean()
    base = overall.loc["Fixed-time"]
    lines += ["\n### Overall (mean over all scenarios and seeds)\n",
              "| Method | Avg wait (s) | Wait change vs Fixed-time | Avg travel (s) | Throughput | ms / decision |", "|---|---|---|---|---|---|"]
    ms = df.groupby("method")["ms_per_decision"].mean()
    for method in [m for m in METHODS if m in overall.index]:
        o = overall.loc[method]
        change = 100 * (o.avg_waiting_time - base.avg_waiting_time) / base.avg_waiting_time  # negative = less waiting
        lines.append(f"| {method} | {o.avg_waiting_time:.1f} | {change:+.1f}% | {o.avg_travel_time:.1f} | "
                     f"{o.throughput:.0f} | {ms[method]:.3f} |")
    (RESULTS / "eval_tables.md").write_text("\n".join(lines) + "\n")
    return "\n".join(lines)
