# Intelligent Adaptive Traffic Signal Control (MARL + XAI)

Four traffic lights in a SUMO 2x2 grid, each controlled by its own reinforcement-learning agent.
Two RL techniques (Independent DQN and MAPPO), two classical baselines (fixed-time and actuated),
eight evaluation metrics, three XAI methods, and a Next.js dashboard.

## 1. Setup

```bash
# Python 3.11 or 3.12
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt                           # also installs SUMO itself (eclipse-sumo)
python tests/test_smoke.py                                # should print "all smoke tests passed"
```

The GUI needs Node.js 20+ and pnpm (or npm):

```bash
cd web && pnpm install
```

## 2. Reproduce everything

```bash
python main.py train --algo dqn --episodes 100            # RL technique 1: IDQN          (~40 min CPU)
python main.py train --algo ppo --episodes 300            # RL technique 2: MAPPO + comm  (~60 min CPU)
python main.py train --algo ppo --no-comm --episodes 300  # ablation: MAPPO without communication
python main.py evaluate                                   # 5 controllers x 4 scenarios x 3 seeds -> results/eval_*.csv/md
python main.py plots                                      # results/figures/*.png, results/convergence.csv
python main.py explain                                    # results/xai/* (SHAP, surrogate tree, counterfactuals)
python main.py export-web                                 # static JSON for the dashboard (web/public/data)
```

Trained weights are already in `models/` and all results in `results/`, so every step can be skipped.

## 3. Demo

```bash
python main.py demo --method MAPPO --scenario incident    # terminal: agents act + explain each phase change
python main.py serve                                      # FastAPI backend on http://localhost:8000
cd web && pnpm dev                                        # dashboard on http://localhost:3000
```

The dashboard works without the backend (it replays pre-computed runs). With the backend running, the
badge in the top bar turns to "Live SUMO": any controller / scenario / seed runs live and the what-if lab
queries the trained networks.

## 4. Code map

| Path | What it does | Owner |
|---|---|---|
| `traffic_rl/env/scenarios.py` | Demand scenarios -> SUMO route files (off-peak, peak, surge, incident) | Member 1 |
| `traffic_rl/env/traffic_env.py` | Multi-agent SUMO environment: state, action, reward, neighbour communication, KPIs | Member 1 (+4 for communication) |
| `traffic_rl/agents/dqn.py` | RL technique 1: Independent Double DQN | Member 2 |
| `traffic_rl/agents/ppo.py` | RL technique 2: MAPPO (shared actor, centralised critic, GAE, clipping) | Member 3 |
| `traffic_rl/agents/baselines.py` | Fixed-time and actuated controllers | Member 4 |
| `traffic_rl/evaluation/` | Evaluation protocol, tables, figures, convergence analysis | Member 5 |
| `traffic_rl/server/` | FastAPI backend and static export for the GUI | Member 5 |
| `traffic_rl/xai/explain.py` | SHAP, decision-tree surrogate, counterfactuals, flip analysis, demo | Member 6 |
| `web/` | Next.js 16 dashboard (simulator: M4, results: M5, explainability: M6, overview: M1) | all |
| `main.py` | Command line entry point | Member 5 |
| `tests/test_smoke.py` | End-to-end smoke test | all |

## 5. Libraries

SUMO 1.29 (`eclipse-sumo`), SUMO-RL 1.4.5, PyTorch, NumPy, pandas, scikit-learn, SHAP, matplotlib,
FastAPI, uvicorn. Web: Next.js 16, React 19, Tailwind CSS 4, Motion, Recharts, Phosphor icons, next-themes.
