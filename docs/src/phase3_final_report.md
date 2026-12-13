<div class="cover" markdown="1">
<div class="kicker">Reinforcement Learning Project, Phase 3</div>
<h1>Intelligent Adaptive Traffic Signal Control</h1>
<p class="sub">Final report: four cooperating traffic-light agents trained with Independent Double DQN and Multi-Agent PPO, evaluated against classic controllers, and explained with SHAP, decision-tree surrogates and counterfactuals</p>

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

## Summary

We built a complete multi-agent reinforcement-learning system for traffic signal control.

- **Simulation:** four traffic lights on a 2 x 2 grid, each controlled by its own agent, simulated vehicle by vehicle in SUMO under four demand scenarios.
- **Learning:** two RL techniques were implemented and trained. **Independent Double DQN (IDQN)** is value-based and off-policy, with independent learners. **MAPPO** is policy-gradient and on-policy, with a shared actor, a centralised critic, neighbour communication and a cooperative reward.
- **Evaluation:** all controllers were compared with **Fixed-time** and **Actuated** control on 60 one-hour runs with held-out seeds.
- **Explainability:** decisions are explained with three XAI methods.

**Main findings**

1. **Learned control works where it matters.** In the peak, incident and off-peak scenarios all three learned controllers cut average waiting time by 20 to 34% compared with Fixed-time. In peak and incident they also beat Actuated control clearly.
2. **IDQN is the most reliable controller overall:** 35.8 s average waiting, 21.8% less than Fixed-time, with no failure in any of the 12 test runs.
3. **MAPPO is the best or close to the best in the regular scenarios, but it is fragile under surge traffic.** It gridlocked in one of three surge runs, and MAPPO-noComm in two.
4. **The XAI tools explain the failure.** In the gridlock the agents' inputs saturate at their normalisation limits and the policy keeps one short phase with 97 to 99.9% probability. SUMO-RL enforces no maximum green, so nothing breaks the loop.
5. **The explanations are useful, but only partly faithful.** A depth-4 tree reproduces MAPPO's choices 70.5% of the time and IDQN's 59.8% of the time. That is good enough to read the main strategy, but not to replace the network.

## 1. Problem and objectives

Fixed-time signals waste green time when demand changes. The objective, unchanged from Phase 1, is to learn signal policies that adapt to the traffic, coordinate between neighbouring junctions and can explain their decisions.

| Objective from Phase 1 | Where it is met |
|---|---|
| Learning agents for traffic signals | four agents, two RL techniques (sections 3 and 4) |
| Multi-agent coordination | communication, cooperative reward, centralised critic, ablation (section 3) |
| Better traffic than classic control | evaluation on 60 held-out runs (section 5) |
| Comparison of RL techniques | section 6 |
| Explainable decisions | SHAP, surrogate tree, counterfactuals, failure analysis (sections 7 and 8) |

## 2. The final system and how the components fit together

<div class="flow"><div><b>1. SUMO</b>2x2 grid, 4 demand scenarios</div><div><b>2. TrafficEnv</b>4 agents: state, action, reward, messages</div><div><b>3. Training</b>IDQN, MAPPO, MAPPO-noComm</div><div><b>4. Evaluation</b>5 controllers x 4 scenarios x 3 seeds</div><div><b>5. XAI</b>SHAP, tree, counterfactuals, text</div><div><b>6. Interface</b>CLI, FastAPI, website</div></div>

All components share one interface. Every controller, learned or not, implements `act(obs)` and returns one phase per junction. Because of that, the evaluation, the XAI module, the backend and the website treat all five methods identically. One program, `main.py`, runs the whole pipeline: `train`, `evaluate`, `plots`, `explain`, `demo`, `export-web` and `serve`.

**Integration checks**

- `tests/test_smoke.py` runs the environment and all controllers end to end.
- `main.py demo` runs a trained policy live and explains every phase change in the terminal.
- The website runs either against the live backend (real SUMO episodes on demand) or entirely from exported data. In the exported mode the trained networks run in the browser, so the what-if lab still queries the real policy. Its outputs match PyTorch to five decimal places.

## 3. The multi-agent system

### 3.1 Agents and their responsibilities

Each of the four junctions (J1, J2, J5, J6) is an autonomous agent responsible only for its own signal. Every 5 seconds it observes its own approaches and chooses one of four green phases: `NS_through`, `NS_left`, `EW_through` or `EW_left`. SUMO-RL adds the 3 s yellow and enforces the 10 s minimum green.

| | Definition |
|---|---|
| State (14) | current phase (one-hot), `can_switch`, elapsed green, queue N/S/E/W, mean waiting time N/S/E/W, all normalised to [0, 1] |
| Messages (+4) | neighbours' mean normalised queues `nbr_queue_N/S/E/W` |
| Action (4) | which phase gets green next; repeating the current one extends it |
| Reward | $r_i = -\frac{1}{10}\left(n^{\text{halted}}_i + \frac{w_i}{100}\right)$ on the agent's incoming lanes |
| Cooperative reward (MAPPO) | $\tilde r_i = r_i + 0.5 \cdot \frac{1}{\lvert\mathcal N(i)\rvert}\sum_{j \in \mathcal N(i)} r_j$ |

### 3.2 How the agents interact

- **Physically, always.** Vehicles leaving one junction arrive at the next, so each agent changes its neighbours' states. In the incident scenario a blocked lane between J1 and J2 spills back across both junctions.
- **Through messages (MAPPO).** Neighbour queues are part of the observation.
- **Through the objective (MAPPO).** The cooperative reward makes a neighbour's congestion costly.
- **Through training (MAPPO).** The centralised critic sees all four observations. At run time each light still acts only on its own observation.

IDQN is the fully independent reference: each agent learns alone and treats its neighbours as part of the environment.

### 3.3 What the interaction contributes: the communication ablation

MAPPO-noComm is MAPPO trained without the neighbour features and without the cooperative reward. Everything else is identical: algorithm, hyperparameters and training scenarios.

| Scenario | MAPPO (s) | MAPPO-noComm (s) |
|---|---|---|
| off-peak | 25.5 | 25.2 |
| peak | 37.0 | 37.3 |
| incident | 32.7 | 31.5 |
| surge | 87.1 (1 of 3 runs gridlocked) | 224.9 (2 of 3 runs gridlocked) |

In normal traffic the two variants are within about 1 s of each other: the local information is enough. In surge traffic the variant with communication failed less often.

With 3 seeds and very large standard deviations this is a hint, not a statistically significant result. Because the ablation removes the messages and the cooperative reward together, it cannot say which of the two made the difference. Two extra training runs, one ablating each, would separate them.

## 4. The two RL algorithms

| | **IDQN** (technique 1) | **MAPPO** (technique 2) |
|---|---|---|
| Family | value-based, off-policy | policy-gradient (actor-critic), on-policy |
| Networks | 4 independent Q-networks, 14 &rarr; 128 &rarr; 128 &rarr; 4 (ReLU) | 1 shared actor (18 + one-hot id &rarr; 128 &rarr; 128 &rarr; 4, tanh) and 1 centralised critic |
| Learning target | Double DQN: $y = r + \gamma\, Q_{\theta^-}\big(s', \arg\max_{a'} Q_\theta(s', a')\big)$ | clipped surrogate $\min\big(\rho_t \hat A_t, \operatorname{clip}(\rho_t, 0.8, 1.2)\hat A_t\big)$ with GAE, $\lambda = 0.95$ |
| Data | replay buffer 50,000, batch 64, soft target $\tau = 0.01$ | fresh rollouts, 8 epochs, mini-batches of 256 |
| Exploration | epsilon-greedy 1.0 &rarr; 0.05 over 18,000 decisions | stochastic policy plus entropy bonus 0.01 |
| Loss and optimiser | Huber, Adam $5\cdot10^{-4}$, clip 10 | PPO + 0.5 value loss − 0.01 entropy, Adam $3\cdot10^{-4}$, clip 0.5 |
| Discount | $\gamma = 0.95$ | $\gamma = 0.95$ |
| Information | own 14 features | 18 features (with messages); the critic sees all agents |
| Training | 100 episodes x 30 min, mixed scenarios, 30 min wall clock | 300 episodes x 30 min, mixed scenarios, 52 min wall clock |

Both algorithms train on randomly mixed scenarios, so each learns a single policy for all traffic conditions. Both trained models are saved in `models/` and are loaded by the evaluation, the XAI module and the website.

## 5. Experimental evaluation

### 5.1 Evaluation methods

| Method | Measures | Why |
|---|---|---|
| **Traffic KPIs over repeated runs** | waiting time (main KPI), travel time, time loss, throughput, queue length and switches per hour, from SUMO trip records | Direct effect on drivers. 5 controllers x 4 scenarios x 3 held-out seeds x 1 h, mean ± standard deviation |
| **Convergence analysis** | training curves, episodes until smoothed waiting stays within 10% of its final value, waiting at episode 100 | Learning speed and stability, and an equal-budget comparison |
| **Average cumulative reward** | sum of local rewards per episode, the same formula for every method | Links results to the optimised objective |
| **Execution time** | ms per decision, training wall-clock time | Real-time feasibility and training cost |

### 5.2 Results

{{file:code/results/results_snapshot.md}}

### 5.3 Interpretation

- **Off-peak (light traffic).** Actuated control is best (23.5 s). With few cars it can end greens early and skip empty phases, and the learned policies come close (25 to 27 s). All of them beat Fixed-time (38.2 s), which keeps serving empty approaches.
- **Peak and incident (heavy, unbalanced traffic).** Every learned controller wins by a wide margin: 37 to 38 s against 53 s (Fixed-time) and 61 s (Actuated) in peak. Actuated is worse than Fixed-time here. It reacts to halted cars only, so it switches often (about 220 switches/h) and spends more time in yellow, while the learned policies hold the busy direction longer when it pays off.
- **Surge.** IDQN is best (44.6 s) and stable. Both MAPPO variants are excellent on some seeds (about 40 s) and gridlock on others. Section 7 analyses why.
- **Throughput** is almost identical across controllers whenever the network does not gridlock, because demand is below capacity. The gains are in delay, not in served volume.
- **Cumulative reward** ranks the controllers in the same order as waiting time within each scenario, which confirms that the reward matches the real objective.
- **Speed.** Every learned policy decides in under 0.1 ms, far inside the 5 s decision interval.

## 6. Comparison and analysis of the two RL techniques

| Criterion | IDQN | MAPPO | Verdict |
|---|---|---|---|
| Waiting time, regular scenarios | 27.1 / 38.3 / 33.4 s | 25.5 / 37.0 / 32.7 s | MAPPO slightly better (1 to 2 s) |
| Waiting time, surge | 44.6 s, no failures | 87.1 s, 1 of 3 runs gridlocked | IDQN clearly more robust |
| Overall mean waiting | **35.8 s** (−21.8%) | 45.6 s (−0.5%) | IDQN, driven by MAPPO's surge failure |
| Equal training budget (episode 100) | 37.2 s | 38.5 s | about equal |
| Episodes to converge | 84 | about 300 (still improving) | IDQN converges faster per episode |
| Final training waiting | 37.7 s (after 100 episodes) | 32.6 s (after 300 episodes) | MAPPO reaches a lower level with 3x the episodes |
| Training stability | smooth curve | repeated collapses between episodes 130 and 280 | IDQN more stable |
| Training cost | about 18 s per episode, 30 min | about 10 s per episode, 52 min | MAPPO cheaper per episode, more episodes |
| Decision time | 0.093 ms | 0.067 ms | both negligible |
| Phase flipping (switch back within 3 decisions) | 21 to 24% of switches | 7 to 15% of switches | MAPPO calmer |
| Surrogate fidelity (depth 4) | 59.8% | 70.5% | MAPPO easier to summarise as rules |

**Analysis.**

- **Data efficiency.** IDQN reuses every transition many times from its replay buffer, so it learns fast per episode and converges after about 84 episodes. MAPPO uses each rollout for 8 epochs and then discards it. It needs more episodes, but each one is cheaper because there are fewer gradient steps.
- **Same budget, same quality.** At an equal budget of 100 episodes the two reach the same waiting time (37.2 s against 38.5 s). MAPPO's lower final training level comes from its three times larger budget, not from a better algorithm per sample.
- **Coordination.** MAPPO's coordination tools (shared actor, centralised critic, messages, cooperative reward) give it a small edge in the regular scenarios, and a smoother, less flip-prone policy.
- **Stochastic training, deterministic execution.** MAPPO is trained as a stochastic policy and evaluated deterministically (argmax). In unfamiliar states this can lock onto one action with very high confidence (section 7). IDQN's epsilon-greedy training kept visiting random actions in every state, which may be why its greedy policy degrades more gracefully. This last point is a hypothesis.
- **Conclusion.** For deployment we would choose IDQN today, for its robustness. MAPPO is the more promising design if the failure in section 7 is fixed, for example with a maximum green, by training on longer episodes with surges, and with features that do not saturate.

## 7. Failure analysis with XAI: why MAPPO gridlocks under surge

We replayed MAPPO on surge seed 1001 (gridlock: 177 s waiting, 1,856 vehicles served) and seed 1002 (normal: 41 s, 2,595 vehicles), logging every decision.

| 10-min block | Share of "keep" decisions, seed 1001 (J1 / J2 / J5 / J6) | Seed 1002 |
|---|---|---|
| 0-10 min | 11% / 11% / 1% / 14% | 12% / 16% / 2% / 14% |
| 30-40 min | 13% / 24% / 8% / 53% | 13% / 18% / 2% / 21% |
| 40-50 min | 48% / 68% / 92% / 97% | 10% / 12% / 0% / 18% |
| 50-60 min | 88% / 87% / 97% / 98% | 11% / 14% / 0% / 24% |

In the failing run the agents gradually stop switching, starting at J6. The longest single green is 520 s at J6, against at most 30 s in the normal run. Queues then fill the lanes and spill back to the other junctions.

**What SHAP and the counterfactuals say about J6 at that moment (t = 2,700 s and 3,300 s):**

> Intersection 6: KEEP NS_left (probability 97.3%, later 99.9%), mainly because S avg wait ≈ 120 s; N avg wait ≈ 120 s; N queue ≈ 15 veh/lane. Factors arguing against it: E queue ≈ 10 veh/lane; W queue ≈ 9 veh/lane.
> *Counterfactual:* if the N queue had been 4 veh/lane instead of 15, the agent would have chosen EW_left.

The explanation shows three things:

1. **Saturated inputs.** Both waiting-time features read exactly 120 s, the normalisation limit, and the elapsed-green feature is at its maximum of 1.0. The policy cannot tell 2 minutes of waiting from 8, or a 60 s green from a 500 s one.
2. **A state outside the training data.** Training episodes are 30 minutes long; evaluation episodes are 60. Queues like these were rare or absent in training, so the shared actor extrapolates. It keeps the short left-turn phase even though only left-turners are served.
3. **No safety net.** SUMO-RL 1.4.5 accepts a `max_green` parameter but does not enforce it, so nothing forces the light to release the other directions.

**Fixes this suggests** (future work):

- enforce a maximum green in the environment;
- train on 60-minute episodes with more surges;
- use features that do not saturate, such as a logarithmic scale or a larger normalisation limit.

This is an example of XAI improving **trust**: it turned an unexplained bad number into a concrete, checkable cause and a list of fixes.

## 8. Explainable AI

### 8.1 Methods

| Method | What it answers | Implementation |
|---|---|---|
| **SHAP** | Which features pushed this decision, and which matter most overall? | KernelExplainer on the policy output for the chosen phase, 15-cluster k-means background, 300 samples. Global importance = mean $\lvert\text{SHAP}\rvert$ over 120 logged decisions |
| **Decision-tree surrogate** | What is the policy's strategy as readable rules, and how far can those rules be trusted? | Depth-4 tree fitted on 70% of logged decisions, fidelity measured on the held-out 30%, and for depths 1 to 8 |
| **Counterfactuals** | What is the smallest change that would have changed the decision? | Each queue, waiting-time and neighbour feature is tried at 41 values in [0, 1]; the smallest single change that flips the argmax is kept |
| Supporting checks | Is the behaviour sensible? | Agreement with the Actuated controller; phase-flipping analysis |

### 8.2 Global explanations

![SHAP global importance, MAPPO](code/results/xai/shap_global_MAPPO.png){: .half}

- **MAPPO** relies most on whether the N-S through phase is active (`phase_NS_through`, 0.125), then on the four queues: S 0.109, W 0.101, N 0.091, E 0.080. `can_switch` follows (0.071). The current phase and the queues drive the decision, which is what a traffic engineer would expect.
- **IDQN**'s strongest features are the four queues: W 3.07, N 3.04, S 2.63, E 2.17. These are in Q-value units, so they cannot be compared with MAPPO's probabilities. Waiting times follow.

**Surrogate fidelity by tree depth**

| Depth | 1 | 2 | 3 | 4 | 5 | 6 | 8 |
|---|---|---|---|---|---|---|---|
| MAPPO | 48.7% | 60.8% | 68.1% | **70.5%** | 75.8% | 77.9% | 80.8% |
| IDQN | 32.1% | 47.5% | 57.9% | **59.8%** | 63.1% | 66.6% | 69.1% |

A four-level tree already captures about 70% of MAPPO's choices: its top rule splits on the current phase, then on elapsed green and the queues. IDQN is harder to summarise, consistent with its noisier, more flip-prone policy.

![Surrogate tree, MAPPO](code/results/xai/surrogate_tree_MAPPO.png)

### 8.3 Explanations of real decisions

These are taken from the logged peak-scenario run (held-out seed) and generated automatically for every decision:

> **MAPPO, J1, t = 55:00:** SWITCH to EW_left, mainly because W avg wait ≈ 33 s; current phase is EW_through; current phase is not NS_through. Factors arguing against it: N neighbour queue ≈ 0 veh/lane; S neighbour queue ≈ 1 veh/lane. *(Actuated would also choose EW_left.)* Counterfactual: if the N queue had been 4 veh/lane instead of 0, the agent would have chosen NS_through.

> **MAPPO, J2, t = 48:10:** KEEP EW_through, mainly because S queue ≈ 0 veh/lane; E queue ≈ 1 veh/lane. Factors arguing against it: N queue ≈ 2 veh/lane; W avg wait ≈ 25 s. Counterfactual: if the W wait had been 39 s instead of 25 s, the agent would have switched to EW_left.

> **IDQN, J5, t = 36:15:** SWITCH to NS_through, mainly because W queue ≈ 0 veh/lane; E avg wait ≈ 12 s; N queue ≈ 1 veh/lane. Factors arguing against it: S queue ≈ 6 veh/lane; current phase is EW_through. *(Actuated would keep EW_through.)* Counterfactual: a W queue of 3 veh/lane would have made it choose EW_through.

![SHAP explanation of one MAPPO decision](code/results/xai/shap_local_MAPPO_0.png){: .half}

### 8.4 How the explanations improve interpretability and trust

- **Interpretability.** Every phase change has a sentence in traffic terms (queues and waiting times), not tensor values. The website shows it beside the moving vehicles.
- **Transparency.** The surrogate rules show the strategy as a whole, and fidelity says honestly how much of it they cover.
- **Trust checks.** The agents agree with the Actuated controller on 29 to 31% of decisions, so they are not copying the classic controller; they behave differently, and better in heavy traffic. The phase-flipping analysis shows IDQN reverses itself much more often than MAPPO: 21 to 24% of its switches against 7 to 15%.
- **Debugging.** Section 7: SHAP and counterfactuals located the exact cause of the surge failure.
- **Interactivity.** The website's what-if lab lets anyone move the queue and waiting-time sliders and watch the real trained policy, and its SHAP explanation, change.

## 9. Graphical interface (bonus)

The Next.js website (`code/web`) has five pages:

- **Overview** with the live network.
- **Simulator:** watch any controller run any scenario, side by side with another, with per-junction explanations of each switch.
- **Results:** every table and chart in this report, interactive.
- **Explainability:** SHAP, fidelity by depth, real explained decisions and the what-if lab.
- **System and team:** the pipeline, the MDP, one page per member, and a code viewer that highlights the important parts of every source file.

It works on phones, tablets and desktops, in light and dark mode. It runs with the Python backend for live simulation, or without any backend from the exported data, so it can be hosted as a static site.

## 10. Limitations and future work

- **Few seeds.** 3 seeds per scenario: the means of the regular scenarios are tight (standard deviation of about 1 s), but the surge results have huge variance. More seeds would sharpen the robustness comparison.
- **Unequal budgets** (100 against 300 episodes). We report the equal-budget comparison at episode 100, but did not train IDQN for 300 episodes.
- **The ablation removes two things at once** (messages and cooperative reward), so their effects cannot be separated.
- **Training and evaluation horizons differ** (30 against 60 minutes), which contributed to the surge failure. Saturating features and the missing maximum green are the other causes.
- **Network size.** A 2 x 2 grid is small. The neighbour-only communication was chosen so that the design scales to larger grids, but we have not tested that.
- **Fidelity.** The surrogate's held-out split is random over decisions from the same episodes, so 70.5% is probably slightly optimistic. For IDQN the tree may also split on neighbour features that IDQN never sees.

## 11. Deliverables and how to run

| Deliverable | Location |
|---|---|
| Final report | this document |
| Source code (organised by component) | `source_code/` (environment, agents, evaluation, XAI, server, web) |
| Trained models | `source_code/models/` |
| Experimental results, tables and figures | `results/` |
| Run instructions and dependencies | `source_code/README.md`, `source_code/requirements.txt` |

```bash
cd code && python -m venv ../.venv && source ../.venv/bin/activate && pip install -r requirements.txt
python main.py train --algo dqn --episodes 100
python main.py train --algo ppo --episodes 300            # add --no-comm for the ablation
python main.py evaluate && python main.py plots && python main.py explain
python main.py demo --method MAPPO --scenario incident    # live, explained decisions
python main.py export-web && python main.py serve         # backend for the website
cd web && pnpm install && pnpm dev
```

## 12. Contributions

| Member | Contribution |
|---|---|
| Mahmoud Gamal Talaat | SUMO network, four demand scenarios, multi-agent environment, observation, reward, episode metrics; Overview page |
| Maram Mahmoud Taha | IDQN: Q-networks, replay buffer, Double DQN target, exploration schedule, training and tuning |
| Mohamed Ibrahim Omar | MAPPO: shared actor, centralised critic, GAE, clipped objective, training of both variants |
| Mariam Mohamed Ali El-Naqeeb | Neighbour communication, cooperative reward, ablation design, Fixed-time and Actuated baselines; Simulator page and site foundation |
| Yahia Khaled Zidan | Evaluation protocol, KPIs, convergence analysis, plots and tables, command line, FastAPI backend, web export; Results page |
| Dai Abdelhamid Gebril | SHAP, decision-tree surrogate, counterfactuals, natural-language explanations, flip analysis; Explainability page |
