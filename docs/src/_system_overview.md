## The whole system in one place

Every member must be able to explain this section, not only their own part. The examiners can ask anyone about any part of the system.

### The problem

Fixed-time traffic lights repeat the same plan whatever the traffic does. When demand changes (a rush hour, a sudden surge on one road, a broken-down car blocking a lane), a fixed plan wastes green time on empty approaches while queues grow on busy ones. Our project replaces the fixed plan with **learning agents**: one reinforcement-learning agent per intersection, which looks at the queues around it and picks the next green phase.

### The road network

We simulate a **2 x 2 grid of four signalised intersections** in **SUMO** (Simulation of Urban MObility), a microscopic traffic simulator in which every car is modelled individually.

| Junction | Position | Neighbours |
|---|---|---|
| J1 (agent id `1`) | top-left | south = J5, east = J2 |
| J2 (agent id `2`) | top-right | south = J6, west = J1 |
| J5 (agent id `5`) | bottom-left | north = J1, east = J6 |
| J6 (agent id `6`) | bottom-right | north = J2, west = J5 |

Each approach has 2 lanes: **lane 0 = straight + right turn**, **lane 1 = left turn only**. There are 8 entry roads around the edge.

### Demand scenarios

Cars arrive as Poisson flows (random arrival times with a given average rate). We built four scenarios in `traffic_rl/env/scenarios.py`:

| Scenario | What happens | Why we test it |
|---|---|---|
| `off_peak` | light, balanced traffic (200 veh/h per entry) | the easy case; adaptive control should not hurt |
| `peak` | morning rush: north-south flow more than doubles (300 to 650 veh/h) in the middle half of the episode | unbalanced, changing demand |
| `surge` | two random entries suddenly get +700 veh/h for a quarter of the episode | sudden, unexpected events |
| `incident` | a broken-down car blocks one lane of the J1-J2 road for half the episode | capacity loss, spill-back between junctions |

During training every episode picks a random scenario (`mixed`), so the agents learn one policy that copes with all of them. Training episodes are 30 simulated minutes, evaluation episodes 60 minutes.

### The Markov Decision Process (MDP)

Each agent faces the same MDP, defined in `traffic_rl/env/traffic_env.py`:

- **State (observation), 14 local numbers:** the current green phase (one-hot, 4 values), whether the minimum green time has passed (`can_switch`), how long the current green has lasted, the queue length on each of the 4 approaches (N, S, E, W) and the average waiting time on each approach. All scaled to roughly 0-1.
- **Communication, 4 more numbers (18 in total):** the queue at each neighbouring junction (`nbr_queue_N/S/E/W`). This is how agents "talk": each one sees how congested its neighbours are.
- **Action, 4 choices:** which phase gets green next: `NS_through`, `NS_left`, `EW_through`, `EW_left`. A decision is taken every 5 s. Changing phase inserts a 3 s yellow, and a green must last at least 10 s.
- **Reward:** `r = -(queued vehicles + total waiting seconds / 100) / 10`, computed on the agent's own incoming lanes. Fewer stopped cars and shorter waits give a higher (less negative) reward. Switching too often is punished automatically, because every switch costs 3 s of yellow during which nobody moves.
- **Cooperative reward (MAPPO only):** `r_i + 0.5 x mean(r of neighbours)`, so an agent is also rewarded for not flooding the next junction.

### The agents and controllers we compare

| Method | Type | Learns? | Communication |
|---|---|---|---|
| Fixed-time | classic baseline: nominal 30 s / 10 s / 30 s / 10 s greens; with decisions every 5 s and a 3 s yellow each phase lasts 35 s or 15 s, so the real greens are about 32 s and 12 s (100 s cycle) | no | none |
| Actuated | classic baseline: extends green while cars keep arriving (gap-out), max 40 s / 15 s, skips empty phases | no | none |
| **IDQN** | RL technique 1: Independent Double Deep Q-Network, one network per junction | yes (value-based, off-policy) | none (14 local features) |
| **MAPPO** | RL technique 2: Multi-Agent PPO, shared actor + centralised critic | yes (policy-gradient, on-policy) | neighbour queues + cooperative reward |
| MAPPO-noComm | ablation: MAPPO without the neighbour features and the cooperative reward | yes | none |

The ablation tests the question "does communication between agents actually help?" by comparing MAPPO with and without it. It removes the neighbour features and the cooperative reward together, so it cannot say which of the two matters, and with 3 seeds per scenario its result is only a hint.

### How the code is organised

```
code/
  main.py                      command line: train, evaluate, plots, explain, demo, export-web, serve
  traffic_rl/
    env/scenarios.py           network file, demand scenarios, route generation          (Member 1)
    env/traffic_env.py         multi-agent environment: observation, reward, metrics     (Member 1, comm part Member 4)
    agents/dqn.py              IDQN                                                       (Member 2)
    agents/ppo.py              MAPPO                                                      (Member 3)
    agents/baselines.py        Fixed-time and Actuated controllers                        (Member 4)
    evaluation/evaluate.py     evaluation protocol, KPI tables                            (Member 5)
    evaluation/plots.py        training curves, KPI bars, heat-map                        (Member 5)
    xai/explain.py             SHAP, decision tree surrogate, counterfactuals              (Member 6)
    server/api.py, export.py   FastAPI backend and static export for the website          (Member 5)
  web/                         Next.js website (the GUI bonus)                            (pages split across members)
  models/                      trained networks (.pt)
  results/                     CSV results, tables, figures
```

### The pipeline from start to finish

<div class="flow">SUMO network + demand &rarr; TrafficEnv (state, reward) &rarr; train IDQN / MAPPO &rarr; evaluate all 5 methods on 4 scenarios x 3 seeds &rarr; plots + tables &rarr; XAI (SHAP, tree, counterfactuals) &rarr; website (simulator, results, explanations)</div>

### How to run it

```bash
cd code
source ../.venv/bin/activate
python main.py train --algo ppo --episodes 300          # MAPPO
python main.py train --algo ppo --episodes 300 --no-comm # MAPPO-noComm
python main.py train --algo dqn --episodes 100          # IDQN
python main.py evaluate                                  # all methods, 4 scenarios, 3 seeds
python main.py plots && python main.py explain
python main.py demo --method MAPPO --scenario incident  # explained decisions in the terminal
python main.py export-web && python main.py serve       # website data + live backend
```

### Libraries we used

SUMO 1.29 and SUMO-RL 1.4.5 (simulation and the traffic-light wrapper), PyTorch (neural networks), NumPy and pandas (data), SHAP and scikit-learn (explainability), Matplotlib (figures), FastAPI (backend), Next.js + React + Tailwind + Motion + Recharts (website).
