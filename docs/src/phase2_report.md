<div class="cover" markdown="1">
<div class="kicker">Reinforcement Learning Project, Phase 2</div>
<h1>Intelligent Adaptive Traffic Signal Control</h1>
<p class="sub">Implementation report: a multi-agent reinforcement-learning system that controls four traffic lights, with two RL techniques, two evaluation methods and explainable decisions</p>

| # | Member | Part |
|---|---|---|---|
| 1 | Mahmoud Gamal Talaat | Traffic environment and MDP |
| 2 | Maram Mahmoud Taha | RL technique 1: Independent Double DQN |
| 3 | Mohamed Ibrahim Omar | RL technique 2: MAPPO |
| 4 | Mariam Mohamed Ali El-Naqeeb | Agent coordination and baselines |
| 5 | Yahia Khaled Zidan | Evaluation, experiments and backend |
| 6 | Dai Abdelhamid Gebril | Explainable AI |

<div class="meta">Approved Phase 1 project: idea 14, Intelligent Adaptive Traffic Signal Control</div>
</div>

## 1. Project overview and objectives

Fixed-time traffic lights repeat the same plan whatever the traffic does. When demand changes (a rush hour, a sudden surge on one road, a broken-down car blocking a lane) a fixed plan gives green time to empty approaches while queues grow on busy ones.

We replace the fixed plan with **one reinforcement-learning agent per intersection**. Every 5 seconds each agent looks at the queues and waiting times around its junction and chooses which phase gets green next.

**Objectives of the implementation**

1. Build a realistic multi-agent environment: four signalised intersections simulated vehicle by vehicle in SUMO, with four demand scenarios.
2. Implement and train two different RL techniques on it: **Independent Double DQN (IDQN)**, which is value-based, and **Multi-Agent PPO (MAPPO)**, which is policy-gradient with a centralised critic.
3. Let the agents interact through **neighbour communication** and a **cooperative reward**, and measure what that interaction adds with an ablation (MAPPO-noComm).
4. Evaluate every controller against two classic baselines (**Fixed-time** and **Actuated**) with at least two evaluation methods: traffic KPIs over repeated runs, and convergence and timing analysis of training.
5. Explain real agent decisions with at least two XAI methods: **SHAP**, a **decision-tree surrogate**, and **counterfactual explanations**.

**Status at this phase:** every component above is implemented, trained and evaluated. The whole pipeline runs from one command-line program, and a website shows it interactively. Section 8 lists what remains for Phase 3.

## 2. System architecture

<div class="flow"><div><b>1. SUMO</b>2x2 road grid, Poisson demand, 4 scenarios</div><div><b>2. TrafficEnv</b>one agent per light: state, action, reward</div><div><b>3. Learning</b>IDQN, MAPPO, MAPPO-noComm</div><div><b>4. Evaluation</b>5 controllers x 4 scenarios x 3 seeds</div><div><b>5. XAI</b>SHAP, surrogate tree, counterfactuals</div><div><b>6. Website</b>simulator, results, explanations</div></div>

| Layer | Code | What it does |
|---|---|---|
| Simulation | `traffic_rl/env/scenarios.py`, `2x2.net.xml` | Road network and the four demand scenarios: off-peak, peak, surge and incident |
| Environment | `traffic_rl/env/traffic_env.py` | Wraps SUMO-RL as a multi-agent environment, builds observations, rewards, communication and episode KPIs |
| Agents | `agents/dqn.py`, `agents/ppo.py`, `agents/baselines.py` | IDQN, MAPPO and the two baselines, all behind the same `act(obs)` interface |
| Evaluation | `evaluation/evaluate.py`, `evaluation/plots.py` | Evaluation protocol, result tables, figures and convergence analysis |
| XAI | `xai/explain.py` | SHAP, decision-tree surrogate, counterfactuals, natural-language text, flip analysis |
| Interface | `main.py`, `server/api.py`, `server/export.py`, `web/` | Command line, FastAPI backend, static export, Next.js website |

Libraries: SUMO 1.29, SUMO-RL 1.4.5, PyTorch, NumPy, pandas, SHAP, scikit-learn, Matplotlib, FastAPI, and Next.js with React for the website.

## 3. The implemented agents

### 3.1 Roles and responsibilities

The system has **four learning agents**, one per traffic light (J1, J2, J5, J6 on a 2 x 2 grid). Each agent:

- is responsible only for its own intersection and decides which of 4 green phases to serve next;
- observes its own approaches, and with communication also the queues at its direct neighbours;
- receives its own reward, which depends on the queues and waiting times on its incoming lanes;
- acts every 5 s. SUMO-RL inserts the 3 s yellow and enforces a 10 s minimum green.

The two baselines use the same per-junction interface but do not learn. **Fixed-time** follows a timer (nominal 30 s / 10 s greens; about 32 s / 12 s in practice because decisions come every 5 s). **Actuated** extends a green while vehicles keep arriving, up to 40 s or 15 s, and skips empty phases.

### 3.2 State, action and reward (the MDP of each agent)

| | Definition |
|---|---|
| **State**, 14 local features | current phase (one-hot, 4), `can_switch` (min green passed), elapsed green time, queue on each approach N/S/E/W (4), mean waiting time on each approach (4). All scaled to about 0 to 1. |
| **Communication**, +4 features (18 in total) | `nbr_queue_N/S/E/W`: mean normalised queue at the neighbouring junction in each direction (0 where there is no neighbour) |
| **Action**, 4 discrete choices | `NS_through`, `NS_left`, `EW_through`, `EW_left`. Choosing the current phase extends it; anything else switches through a 3 s yellow. |
| **Reward** | $r_i = -\frac{1}{10}\left(n^{\text{halted}}_i + \frac{w_i}{100}\right)$ on the agent's incoming lanes, where $n^{\text{halted}}_i$ is the number of halted vehicles and $w_i$ their total waiting seconds |
| **Cooperative reward** (MAPPO only) | $\tilde r_i = r_i + 0.5 \cdot \frac{1}{\lvert\mathcal N(i)\rvert}\sum_{j \in \mathcal N(i)} r_j$, so flooding a neighbour costs the agent too |

Switching too often is punished without an explicit term: every switch costs a 3 s yellow during which nobody moves.

### 3.3 How the agents interact

The agents interact in three ways, and IDQN serves as the fully independent reference:

1. **Communication.** Each agent's observation includes its neighbours' queues, so a light can prepare for a platoon heading its way (MAPPO).
2. **Cooperation.** The cooperative reward makes a neighbour's congestion part of an agent's own objective (MAPPO).
3. **Centralised training.** MAPPO's critic sees all four observations during training. Execution stays decentralised: each light acts only on its own observation.
4. **Physical coupling, always present.** Cars that leave one junction arrive at the next one, so every agent's actions change its neighbours' states. This holds even for IDQN, which treats its neighbours as part of the environment.

Evidence that the agents really interact is in section 6: in the incident scenario a blocked lane between J1 and J2 spills back, and the learned controllers keep waiting times far below the baselines. The MAPPO versus MAPPO-noComm comparison isolates what communication and cooperation add.

## 4. The two RL techniques

### 4.1 RL technique 1: Independent Double DQN (IDQN), value-based and off-policy

Each junction has its own Q-network: an MLP 14 &rarr; 128 &rarr; 128 &rarr; 4 with ReLU, which outputs one Q-value per phase.

- **Target.** Double DQN removes the over-estimation of plain DQN: the online network picks the next action and the target network scores it.
  $y = r + \gamma\, Q_{\theta^-}\big(s', \arg\max_{a'} Q_\theta(s', a')\big)$, with $\gamma = 0.95$
- **Replay buffer** of 50,000 transitions per agent, with mini-batches of 64, which breaks the correlation between consecutive steps.
- **Soft target update** $\theta^- \leftarrow 0.01\,\theta + 0.99\,\theta^-$ after every gradient step; **Huber loss**, Adam with learning rate $5\cdot10^{-4}$, gradient clipping at 10.
- **Exploration:** epsilon-greedy, decaying linearly from 1.0 to 0.05 over 18,000 decisions per agent.
- **Training:** 100 episodes of 30 simulated minutes on randomly mixed scenarios, without communication (14 features).

**Role in the problem:** the simplest scalable multi-agent learner. Each light learns its own value function, and its neighbours are simply part of a changing environment.

### 4.2 RL technique 2: Multi-Agent PPO (MAPPO), policy-gradient with a centralised critic

- **Shared actor:** one MLP (18 features plus a one-hot agent id &rarr; 128 &rarr; 128 &rarr; 4, tanh) gives a softmax policy for all four junctions, so it learns from four times more data and can still act differently per junction.
- **Centralised critic:** an MLP over all four agents' observations estimates the value of the global situation. It is used only for training (CTDE: centralised training, decentralised execution).
- **Clipped objective**, with clip ratio 0.2, 8 epochs per batch and mini-batches of 256:
  $L^{\text{CLIP}}(\theta) = \mathbb{E}_t\big[\min\big(\rho_t \hat A_t,\ \operatorname{clip}(\rho_t, 0.8, 1.2)\,\hat A_t\big)\big]$, where $\rho_t = \pi_\theta(a_t\mid s_t)/\pi_{\theta_\text{old}}(a_t\mid s_t)$
- **GAE** with $\lambda = 0.95$ and $\gamma = 0.95$; entropy bonus 0.01, value-loss weight 0.5, Adam with learning rate $3\cdot10^{-4}$, gradient clipping at 0.5.
- **Training:** 300 episodes on mixed scenarios, with communication and the cooperative reward.
- **Ablation MAPPO-noComm:** the same algorithm and settings, trained without the 4 neighbour features and without the cooperative reward.

**Role in the problem:** a coordination-aware learner. The shared actor, the global critic, communication and the cooperative reward all target the non-stationarity and credit-assignment problems that independent learners have.

## 5. Evaluation methods

We use four evaluation methods. Two are required.

| Method | What it measures | Why it matters |
|---|---|---|
| **1. Traffic KPIs over repeated runs** | Average waiting time (main KPI), travel time, time loss, throughput, average queue and switches per hour, from SUMO's own trip records | Shows directly whether drivers are better off. 5 controllers x 4 scenarios x 3 held-out seeds, one simulated hour each, reported as mean ± standard deviation |
| **2. Convergence analysis** | Training curves; the episode after which smoothed waiting stays within 10% of its final level; waiting at episode 100 | Learning speed and stability; episode 100 is the equal-budget comparison of the two algorithms |
| **3. Average cumulative reward** | Sum of the local reward over an episode, computed the same way for every method | Ties the result back to the objective the agents optimise |
| **4. Execution time** | Milliseconds per decision; wall-clock training time | Whether the policies are fast enough for real-time control |

The evaluation seeds (1000 to 1002) are never used in training (training uses seeds 0 onwards), so every test runs on traffic the agents have not seen.

## 6. Experimental results

{{file:code/results/results_snapshot.md}}

## 7. The XAI methods

| Method | Type | How it is used |
|---|---|---|
| **SHAP** (KernelExplainer, 15-cluster k-means background) | local and global feature attribution | For a single decision: how much each feature pushed the probability (MAPPO) or the Q-value (IDQN) of the chosen phase. Global importance: mean $\lvert\text{SHAP}\rvert$ over 120 logged decisions |
| **Decision-tree surrogate** | rule-based model distillation | A depth-4 tree trained to imitate the policy on 70% of logged decisions. Its rules are readable, and its **fidelity** on the other 30% says how far they can be trusted |
| **Counterfactual explanations** | contrastive | The smallest change of one queue or waiting-time feature that would flip the decision |

These are combined into a **plain-language explanation** of every decision, which is compared with what the Actuated controller would have done at the same moment. A real example from the peak scenario:

> Intersection 1: SWITCH to EW_left, mainly because W avg wait ≈ 33 s; current phase is EW_through; current phase is not NS_through. Factors arguing against it: N neighbour queue ≈ 0 veh/lane; S neighbour queue ≈ 1 veh/lane. *Counterfactual:* if the N queue had been 4 veh/lane instead of 0, the agent would have chosen NS_through.

![Global SHAP importance for MAPPO](code/results/xai/shap_global_MAPPO.png){: .half}

## 8. Implementation progress and remaining work

| Component | Status |
|---|---|
| SUMO network, 4 scenarios, multi-agent environment, communication | done |
| IDQN, MAPPO and MAPPO-noComm: implemented and trained | done |
| Fixed-time and Actuated baselines | done |
| Evaluation protocol, KPI tables, figures, convergence analysis | done |
| SHAP, decision-tree surrogate, counterfactuals, plain-language explanations | done |
| Command-line program, FastAPI backend, website (bonus GUI) | done |
| Final analysis and comparison of the two techniques, failure analysis (surge gridlocks), final report | Phase 3 |

**Planned for Phase 3:** a full comparison and analysis of IDQN and MAPPO, an explanation of the surge failures with the XAI tools, integration checks of the complete system, and the final report.

## 9. Demonstration and how to run

```bash
cd code && source ../.venv/bin/activate
python main.py demo --method MAPPO --scenario incident   # four agents deciding, each decision explained
python main.py demo --method IDQN --scenario peak        # the second RL technique
python main.py evaluate && python main.py plots          # evaluation component
python main.py explain                                   # XAI component (SHAP, tree, counterfactuals)
python main.py export-web && python main.py serve        # website data and live backend
cd web && pnpm install && pnpm dev                       # website on http://localhost:3000
```

The website shows the demonstration items:

- **Simulator:** the four agents controlling the network live, either RL technique next to a baseline.
- **Results:** the evaluation tables and curves.
- **Explainability:** SHAP, the surrogate rules, real explained decisions, and a what-if lab that runs the trained network.

Installation and all commands are in `source_code/README.md`.
