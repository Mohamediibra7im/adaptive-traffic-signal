"""Write code/results/results_snapshot.md from the result CSVs. Every study guide and both reports include it,
so all PDFs quote the same numbers. build_pdfs.py runs this first; it can also be run on its own."""
import json
from pathlib import Path

import pandas as pd

R = str(Path(__file__).resolve().parent.parent / "code" / "results") + "/"
d = pd.read_csv(R + "eval_results.csv")
conv = pd.read_csv(R + "convergence.csv", index_col=0)
xai = json.load(open(R + "xai/xai_report.json"))
M = ["Fixed-time", "Actuated", "IDQN", "MAPPO", "MAPPO-noComm"]
S = ["off_peak", "peak", "surge", "incident"]
g = d.groupby(["scenario", "method"])
mean, std = g.mean(numeric_only=True), g.std(numeric_only=True)
o = d.groupby("method").mean(numeric_only=True)
med = d.groupby(["method", "scenario"]).avg_waiting_time.median().unstack()
ft = o.loc["Fixed-time", "avg_waiting_time"]
L = []
w = L.append
w("Evaluation protocol: 5 controllers x 4 scenarios x 3 held-out seeds (1000, 1001, 1002, never used in training), one simulated hour per run, deterministic policies. 60 runs in total.\n")
w("**Average waiting time per vehicle (s), mean ± std over the 3 seeds** (lower is better; best per row in bold)\n")
w("| Scenario | " + " | ".join(M) + " |"); w("|---" * (len(M) + 1) + "|")
for s in S:
    best = min(M, key=lambda m: mean.loc[(s, m), "avg_waiting_time"])
    cells = [f"{mean.loc[(s,m),'avg_waiting_time']:.1f} ± {std.loc[(s,m),'avg_waiting_time']:.1f}" for m in M]
    cells = [f"**{c}**" if m == best else c for c, m in zip(cells, M)]
    w(f"| {s} | " + " | ".join(cells) + " |")
w("\n**Overall, mean over all 12 runs per controller**\n")
w("| Controller | Avg wait (s) | Waiting vs Fixed-time | Travel time (s) | Time loss (s) | Throughput (veh/h) | Switches/h | ms per decision |")
w("|---|---|---|---|---|---|---|---|")
for m in M:
    r = o.loc[m]; imp = 100 * (ft - r.avg_waiting_time) / ft
    w(f"| {m} | {r.avg_waiting_time:.1f} | {'-' if m=='Fixed-time' else f'{-imp:+.1f}%'} | {r.avg_travel_time:.1f} | {r.avg_time_loss:.1f} | {r.throughput:.0f} | {r.switches_per_hour:.0f} | {r.ms_per_decision:.3f} |")
w("\nNegative percentages mean less waiting than Fixed-time (better). ")
w("\n**Surge scenario, every seed** (the one place where the learning agents differ sharply)\n")
w("| Controller | seed 1000 | seed 1001 | seed 1002 | median |"); w("|---|---|---|---|---|")
for m in M:
    v = d[(d.scenario == "surge") & (d.method == m)].sort_values("seed")
    cells = [f"{a:.0f} s / {t} veh" for a, t in zip(v.avg_waiting_time, v.throughput)]
    w(f"| {m} | " + " | ".join(cells) + f" | {med.loc[m,'surge']:.0f} s |")
w("\nEach cell is average waiting time / vehicles that finished their trip. A waiting time above 150 s with a throughput far below the other controllers means the network **gridlocked**: queues spilled back across junctions and traffic stopped flowing.\n")
w("**Training and convergence** (training uses its own seeds and random scenarios)\n")
w("| Method | Episodes trained | Episodes to converge | Wait, first 10 episodes (s) | Wait at episode 100 (s) | Wait, last 10 episodes (s) | Training time (min) |")
w("|---|---|---|---|---|---|---|")
for m, n in (("IDQN", 100), ("MAPPO", 300), ("MAPPO-noComm", 300)):
    r = conv.loc[m]
    w(f"| {m} | {n} | {r.episodes_to_converge:.0f} | {r.first10_avg_wait:.1f} | {r.wait_at_ep100:.1f} | {r.final_avg_wait:.1f} | {r.training_time_min:.0f} |")
w("\n'Episodes to converge' is the first episode after which the 10-episode moving average of waiting time stays within 10% of its final level. 'Wait at episode 100' is the only comparison at an equal training budget.\n")
w("**Explainability**\n")
w("| Policy | Surrogate tree fidelity (depth 4, held-out) | Agreement with Actuated |"); w("|---|---|---|")
for m in ("MAPPO", "IDQN"):
    w(f"| {m} | {100*xai[m]['surrogate_fidelity']:.1f}% | {100*xai[m]['agreement_with_actuated']:.1f}% |")
w("\n![Controller comparison per scenario](code/results/figures/kpi_comparison.png)\n")
w("![Waiting-time reduction compared with Fixed-time](code/results/figures/improvement_heatmap.png){: .half}\n")
w("![Training curves](code/results/figures/training_curves.png)\n")
w("**What the numbers say**\n")
w(f"- In the three regular scenarios (off-peak, peak, incident) all three learning controllers beat Fixed-time by 20 to 34% on waiting time, and in peak and incident they also beat Actuated clearly. Actuated is best only in light off-peak traffic.")
w(f"- Over all runs IDQN is the strongest and most reliable controller: {o.loc['IDQN','avg_waiting_time']:.1f} s average waiting, {100*(ft-o.loc['IDQN','avg_waiting_time'])/ft:.1f}% less than Fixed-time, and it never gridlocked.")
sw = d[(d.scenario == "surge") & (d.avg_waiting_time > 150)].switches_per_hour
w(f"- MAPPO is as good as or better than IDQN in off-peak, peak and incident, but gridlocked on one surge seed (1001) and MAPPO-noComm on two (1000 and 1001). These runs dominate their overall means. Without its gridlock MAPPO's surge median ({med.loc['MAPPO','surge']:.0f} s) is close to IDQN's ({med.loc['IDQN','surge']:.0f} s); MAPPO-noComm's median ({med.loc['MAPPO-noComm','surge']:.0f} s) is itself a gridlocked run.")
w(f"- In the gridlocked runs the agents switched phase far less often ({sw.min():.0f} to {sw.max():.0f} switches/h against about 237 normally). That is an observation, not a proven cause; a likely contributor is that SUMO-RL does not enforce a maximum green, so nothing forces a light to release a blocked approach.")
w(f"- With communication and the cooperative reward MAPPO gridlocked once instead of twice in surge ({mean.loc[('surge','MAPPO'),'avg_waiting_time']:.0f} s against {mean.loc[('surge','MAPPO-noComm'),'avg_waiting_time']:.0f} s mean waiting). With 3 seeds and standard deviations of 77 s and 163 s this is a hint, not a significant result, and the ablation removes both features at once, so it cannot say which one helped. In the other three scenarios the two variants are within about 1 s of each other.")
w(f"- All learned policies decide in under 0.1 ms, so they easily run in real time; training cost {conv.loc['IDQN','training_time_min']:.0f} min for IDQN (100 episodes) and about {conv.loc['MAPPO','training_time_min']:.0f} min for each MAPPO variant (300 episodes).")


def main():
    (Path(R) / "results_snapshot.md").write_text("\n".join(L) + "\n")
    print("  code/results/results_snapshot.md")


if __name__ == "__main__":
    main()
