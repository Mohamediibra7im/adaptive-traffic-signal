Evaluation protocol: 5 controllers x 4 scenarios x 3 held-out seeds (1000, 1001, 1002, never used in training), one simulated hour per run, deterministic policies. 60 runs in total.

**Average waiting time per vehicle (s), mean ± std over the 3 seeds** (lower is better; best per row in bold)

| Scenario | Fixed-time | Actuated | IDQN | MAPPO | MAPPO-noComm |
|---|---|---|---|---|---|
| off_peak | 38.2 ± 0.6 | **23.5 ± 1.2** | 27.1 ± 1.1 | 25.5 ± 1.2 | 25.2 ± 0.8 |
| peak | 53.2 ± 1.8 | 61.2 ± 5.8 | 38.3 ± 0.7 | **37.0 ± 0.7** | 37.3 ± 2.6 |
| surge | 50.3 ± 0.5 | 48.0 ± 4.9 | **44.6 ± 7.7** | 87.1 ± 77.5 | 224.9 ± 163.3 |
| incident | 41.5 ± 0.3 | 48.9 ± 1.8 | 33.4 ± 0.8 | 32.7 ± 1.0 | **31.5 ± 0.7** |

**Overall, mean over all 12 runs per controller**

| Controller | Avg wait (s) | Waiting vs Fixed-time | Travel time (s) | Time loss (s) | Throughput (veh/h) | Switches/h | ms per decision |
|---|---|---|---|---|---|---|---|
| Fixed-time | 45.8 | - | 91.2 | 57.2 | 2527 | 144 | 0.001 |
| Actuated | 45.4 | -0.9% | 96.3 | 62.3 | 2519 | 223 | 0.092 |
| IDQN | 35.8 | -21.8% | 84.2 | 50.2 | 2531 | 236 | 0.093 |
| MAPPO | 45.6 | -0.5% | 95.1 | 61.3 | 2459 | 232 | 0.067 |
| MAPPO-noComm | 79.7 | +74.0% | 129.2 | 95.6 | 2314 | 223 | 0.075 |

Negative percentages mean less waiting than Fixed-time (better). 

**Surge scenario, every seed** (the one place where the learning agents differ sharply)

| Controller | seed 1000 | seed 1001 | seed 1002 | median |
|---|---|---|---|---|
| Fixed-time | 50 s / 2599 veh | 50 s / 2651 veh | 51 s / 2651 veh | 50 s |
| Actuated | 42 s / 2607 veh | 51 s / 2660 veh | 51 s / 2589 veh | 51 s |
| IDQN | 39 s / 2613 veh | 42 s / 2654 veh | 53 s / 2667 veh | 42 s |
| MAPPO | 44 s / 2599 veh | 177 s / 1856 veh | 41 s / 2595 veh | 44 s |
| MAPPO-noComm | 283 s / 1349 veh | 351 s / 1343 veh | 40 s / 2610 veh | 283 s |

Each cell is average waiting time / vehicles that finished their trip. A waiting time above 150 s with a throughput far below the other controllers means the network **gridlocked**: queues spilled back across junctions and traffic stopped flowing.

**Training and convergence** (training uses its own seeds and random scenarios)

| Method | Episodes trained | Episodes to converge | Wait, first 10 episodes (s) | Wait at episode 100 (s) | Wait, last 10 episodes (s) | Training time (min) |
|---|---|---|---|---|---|---|
| IDQN | 100 | 84 | 134.6 | 37.2 | 37.7 | 30 |
| MAPPO | 300 | 299 | 106.8 | 38.5 | 32.6 | 52 |
| MAPPO-noComm | 300 | 290 | 107.8 | 83.9 | 31.0 | 52 |

'Episodes to converge' is the first episode after which the 10-episode moving average of waiting time stays within 10% of its final level. 'Wait at episode 100' is the only comparison at an equal training budget.

**Explainability**

| Policy | Surrogate tree fidelity (depth 4, held-out) | Agreement with Actuated |
|---|---|---|
| MAPPO | 70.5% | 30.7% |
| IDQN | 59.8% | 28.7% |

![Controller comparison per scenario](code/results/figures/kpi_comparison.png)

![Waiting-time reduction compared with Fixed-time](code/results/figures/improvement_heatmap.png){: .half}

![Training curves](code/results/figures/training_curves.png)

**What the numbers say**

- In the three regular scenarios (off-peak, peak, incident) all three learning controllers beat Fixed-time by 20 to 34% on waiting time, and in peak and incident they also beat Actuated clearly. Actuated is best only in light off-peak traffic.
- Over all runs IDQN is the strongest and most reliable controller: 35.8 s average waiting, 21.8% less than Fixed-time, and it never gridlocked.
- MAPPO is as good as or better than IDQN in off-peak, peak and incident, but gridlocked on one surge seed (1001) and MAPPO-noComm on two (1000 and 1001). These runs dominate their overall means. Without its gridlock MAPPO's surge median (44 s) is close to IDQN's (42 s); MAPPO-noComm's median (283 s) is itself a gridlocked run.
- In the gridlocked runs the agents switched phase far less often (145 to 172 switches/h against about 237 normally). That is an observation, not a proven cause; a likely contributor is that SUMO-RL does not enforce a maximum green, so nothing forces a light to release a blocked approach.
- With communication and the cooperative reward MAPPO gridlocked once instead of twice in surge (87 s against 225 s mean waiting). With 3 seeds and standard deviations of 77 s and 163 s this is a hint, not a significant result, and the ablation removes both features at once, so it cannot say which one helped. In the other three scenarios the two variants are within about 1 s of each other.
- All learned policies decide in under 0.1 ms, so they easily run in real time; training cost 30 min for IDQN (100 episodes) and about 52 min for each MAPPO variant (300 episodes).
