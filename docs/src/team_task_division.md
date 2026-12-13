<div class="cover">
<div class="kicker">Reinforcement Learning Project, Phase 2 and Phase 3</div>
<h1>Intelligent Adaptive Traffic Signal Control</h1>
<p class="sub">Team task division and system overview</p>
<div class="meta">Multi-agent reinforcement learning (IDQN and MAPPO) with explainable decisions, on a SUMO road network</div>
</div>

<div class="pagebreak"></div>

## How the work is divided

The project has six parts of about the same size. Each part has **one owner** who wrote it and must defend it in the discussion, and every part touches at least one other part, so each member also has to understand the parts next to theirs. Every member also owns one page of the website (the GUI bonus).

| # | Member | Owns | Website page |
|---|---|---|---|---|
| 1 | Mahmoud Gamal Talaat | Traffic environment and MDP: SUMO network, the four demand scenarios, observation, action, reward, episode metrics | Overview |
| 2 | Maram Mahmoud Taha | RL technique 1: Independent Double DQN (replay buffer, target network, epsilon-greedy), its training and tuning | (IDQN parts of Results) |
| 3 | Mohamed Ibrahim Omar | RL technique 2: MAPPO (shared actor, centralised critic, GAE, clipped objective), its training and tuning | (MAPPO parts of Results) |
| 4 | Mariam Mohamed Ali El-Naqeeb | Multi-agent coordination (neighbour communication, cooperative reward, the no-communication ablation) and the two baselines (Fixed-time, Actuated) | Simulator, live network canvas, site foundation |
| 5 | Yahia Khaled Zidan | Evaluation protocol and KPIs, convergence analysis, plots and tables, command line, FastAPI backend, web export | Results |
| 6 | Dai Abdelhamid Gebril | Explainable AI: SHAP, decision-tree surrogate, counterfactuals, natural-language explanations | Explainability |

### Why this split is balanced

- **Members 2 and 3** each own one complete RL algorithm from network design to trained model. These are the two heaviest theory topics, so neither has a GUI page of their own; they present their algorithm's curves and numbers on the Results page together with Member 5.
- **Members 1 and 4** own the two halves of the multi-agent system: Member 1 builds the world each agent lives in (state, action, reward), Member 4 builds how the agents relate to each other (communication, cooperation) and the controllers we compare against. Both also have substantial GUI work.
- **Members 5 and 6** own the two analysis halves the rubric asks for: evaluation (at least two methods with results) and XAI (at least two methods, used on real decisions). Each also owns the website page that shows their work.

### Who works with whom

| Interface | Members | What has to agree |
|---|---|---|
| Environment &harr; algorithms | 1, 2, 3 | observation size (14 or 18), action meaning, reward scale |
| Communication &harr; MAPPO | 4, 3 | the 4 neighbour features and the 0.5 cooperative weight |
| Algorithms &harr; evaluation | 2, 3, 5 | how a trained model is loaded and run deterministically |
| Algorithms &harr; XAI | 2, 3, 6 | `policy_fn`: a function from observation to action scores |
| Evaluation &harr; website | 5, 4 | the JSON format of results and simulation replays |

<div class="pagebreak"></div>

## Where each grading criterion is answered

| Phase | Criterion | Marks | Where in the project | Defended by |
|---|---|---|---|---|
| 2 | Implementation of at least two agents | 0.5 | four traffic-light agents in `env/traffic_env.py`; IDQN and MAPPO controllers | 1, 4 |
| 2 | Agents' roles and responsibilities | 0.5 | one agent per junction, its own state/action/reward; Phase 2 report section 3 | 1 |
| 2 | Agents' interaction and decision-making | 0.5 | neighbour-queue messages, cooperative reward, centralised critic | 4, 3 |
| 2 | First RL algorithm | 0.5 | `agents/dqn.py` (IDQN) | 2 |
| 2 | Second RL algorithm | 0.5 | `agents/ppo.py` (MAPPO) | 3 |
| 2 | Two evaluation methods with results | 0.5 | KPI evaluation over 4 scenarios x 3 seeds, convergence analysis, cumulative reward, execution time | 5 |
| 3 | Completion and functionality of the final system | 1.0 | `main.py` end to end, website with live SUMO simulation | all |
| 3 | Integration of all components | 0.25 | one CLI and one backend running env, agents, evaluation and XAI together | 5 |
| 3 | Both agents and their interaction | 0.5 | MAPPO vs MAPPO-noComm ablation tests the effect of interaction (message and cooperative reward removed together) | 4 |
| 3 | Both RL algorithms work | 0.5 | trained models in `models/`, training curves | 2, 3 |
| 3 | Comparison and analysis of the two RL techniques | 0.5 | Phase 3 report, comparison chapter | 2, 3 |
| 3 | At least two evaluation methods | 0.5 | KPIs, convergence, reward, timing | 5 |
| 3 | Results analysis and interpretation | 0.5 | Phase 3 report, results chapter | 5 |
| 3 | At least two XAI methods | 0.5 | SHAP, decision-tree surrogate, counterfactuals | 6 |
| 3 | Explanations of actual agent decisions | 0.5 | `results/xai/decisions_*.csv`, report examples, website "why did it switch" panel | 6 |
| 3 | Final report and organised code | 0.25 | `Phase 3 - Final System/` | all |
| Bonus | GUI | 2 | Next.js website in `code/web` | 1, 4, 5, 6 |

## How to prepare for the discussion

1. Read the system overview below until you can draw the pipeline from memory.
2. Read your own study guide fully, then open each file it mentions and find the lines it talks about.
3. Run the demo once yourself: `python main.py demo --method MAPPO --scenario incident`.
4. Read the questions at the end of your guide and answer them out loud without looking.
5. Read the "neighbouring parts" section of the two members you work with most (table above).

{{file:docs/src/_system_overview.md}}

## Results at a glance

{{file:code/results/results_snapshot.md}}
