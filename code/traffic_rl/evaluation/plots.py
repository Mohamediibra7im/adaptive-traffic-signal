"""Figures for the report: training curves, convergence, KPI comparison per scenario."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .evaluate import METHODS, RESULTS

FIG = RESULTS / "figures"
COLORS = {"Fixed-time": "#9ca3af", "Actuated": "#f59e0b", "IDQN": "#2563eb", "MAPPO-noComm": "#a855f7", "MAPPO": "#16a34a"}
TRAIN = {"IDQN": "train_idqn.csv", "MAPPO": "train_mappo.csv", "MAPPO-noComm": "train_mappo_nocomm.csv"}


def smooth(y, k=10):
    return pd.Series(y).rolling(k, min_periods=1).mean().to_numpy()


def training_curves():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    conv = {}
    for name, f in TRAIN.items():
        p = RESULTS / f
        if not p.exists():
            continue
        df = pd.read_csv(p)
        for ax, col, lab in ((axes[0], "cumulative_reward", "Training reward (MAPPO includes its 0.5x neighbour term)"),
                             (axes[1], "avg_waiting_time", "Avg waiting time per vehicle (s)")):
            ax.plot(df.episode, df[col], color=COLORS[name], alpha=0.18)
            ax.plot(df.episode, smooth(df[col]), color=COLORS[name], lw=2, label=name)
            ax.set_xlabel("training episode"); ax.set_ylabel(lab); ax.grid(alpha=0.3)
        # convergence: first episode where the smoothed waiting time stays within 10% of its final level
        s = smooth(df.avg_waiting_time)
        final = s[-10:].mean()
        within = np.abs(s - final) <= 0.10 * final
        ep = next((i for i in range(len(s)) if within[i:].all()), len(s) - 1)
        conv[name] = {"episodes_to_converge": int(ep), "final_avg_wait": float(final),
                      "first10_avg_wait": float(df.avg_waiting_time[:10].mean()),
                      # equal-budget comparison: every method has at least 100 episodes
                      "wait_at_ep100": float(df.avg_waiting_time[df.episode.between(90, 99)].mean()),
                      "last10_reward_std": float(df.cumulative_reward[-10:].std()),
                      "training_time_min": float(df.wall_time_s.iloc[-1] / 60)}
    axes[0].set_title("Learning curves (10-episode moving average)")
    axes[1].set_title("Convergence of the main KPI during training")
    axes[0].legend()
    fig.tight_layout(); fig.savefig(FIG / "training_curves.png", dpi=150); plt.close(fig)
    pd.DataFrame(conv).T.to_csv(RESULTS / "convergence.csv")
    return conv


def kpi_bars(df):
    kpis = [("avg_waiting_time", "Avg waiting time (s) ↓"), ("avg_travel_time", "Avg travel time (s) ↓"),
            ("throughput", "Throughput (vehicles) ↑"), ("avg_queue", "Avg halted vehicles ↓")]
    scen = list(df.scenario.unique())
    methods = [m for m in METHODS if m in df.method.unique()]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    w = 0.8 / len(methods)
    for ax, (k, lab) in zip(axes.flat, kpis):
        g = df.groupby(["scenario", "method"])[k].agg(["mean", "std"])
        for i, m in enumerate(methods):
            means = [g.loc[(s, m), "mean"] for s in scen]
            stds = [g.loc[(s, m), "std"] for s in scen]
            ax.bar(np.arange(len(scen)) + i * w - 0.4 + w / 2, means, w, yerr=stds, label=m, color=COLORS[m], capsize=2)
        ax.set_xticks(range(len(scen))); ax.set_xticklabels(scen); ax.set_title(lab); ax.grid(axis="y", alpha=0.3)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Controller comparison per scenario (mean ± std over seeds, 1-hour episodes)")
    fig.tight_layout(); fig.savefig(FIG / "kpi_comparison.png", dpi=150); plt.close(fig)


def improvement_heatmap(df):
    g = df.groupby(["method", "scenario"]).avg_waiting_time.mean().unstack()
    imp = 100 * (g.loc["Fixed-time"] - g) / g.loc["Fixed-time"]
    imp = imp.loc[[m for m in METHODS if m in imp.index], [s for s in ("off_peak", "peak", "surge", "incident") if s in imp.columns]]
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    im = ax.imshow(imp.values, cmap="RdYlGn", vmin=-60, vmax=60, aspect="auto")
    ax.set_xticks(range(imp.shape[1])); ax.set_xticklabels(imp.columns)
    ax.set_yticks(range(imp.shape[0])); ax.set_yticklabels(imp.index)
    for i in range(imp.shape[0]):
        for j in range(imp.shape[1]):
            ax.text(j, i, f"{imp.values[i, j]:+.0f}%", ha="center", va="center", fontsize=9)
    ax.set_title("Waiting-time reduction vs fixed-time control")
    fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03, label="% less waiting (green = better)"); fig.tight_layout()
    fig.savefig(FIG / "improvement_heatmap.png", dpi=150); plt.close(fig)


def make_all():
    FIG.mkdir(parents=True, exist_ok=True)
    conv = training_curves()
    print("convergence:", conv)
    p = RESULTS / "eval_results.csv"
    if p.exists():
        df = pd.read_csv(p)
        kpi_bars(df)
        improvement_heatmap(df)
    print(f"figures written to {FIG}")
