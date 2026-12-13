# Intelligent Adaptive Traffic Signal Control

Multi-agent reinforcement learning for four traffic lights on a SUMO 2x2 grid, with explainable decisions.

- **Two RL techniques:** Independent Double DQN (value-based) and MAPPO (policy-gradient with a centralised critic, neighbour communication and a cooperative reward), plus a MAPPO-noComm ablation.
- **Two baselines:** Fixed-time and Actuated control.
- **Evaluation:** traffic KPIs over 5 controllers x 4 scenarios x 3 held-out seeds, convergence analysis, cumulative reward and decision time.
- **Explainability:** SHAP, decision-tree surrogates with measured fidelity, and counterfactuals, turned into plain-language explanations.
- **Website:** a Next.js site with a simulator, results, explanations, a what-if lab and a code viewer.

| Average waiting time (s) | Fixed-time | Actuated | IDQN | MAPPO |
|---|---|---|---|---|
| Off-peak | 38.2 | **23.5** | 27.1 | 25.5 |
| Peak | 53.2 | 61.2 | 38.3 | **37.0** |
| Surge | 50.3 | 48.0 | **44.6** | 87.1 |
| Incident | 41.5 | 48.9 | 33.4 | **32.7** |

## Repository layout

```
.
├── code/                            source code (single source of truth)
│   ├── traffic_rl/
│   │   ├── env/                     SUMO network, demand scenarios, multi-agent environment
│   │   ├── agents/                  IDQN, MAPPO, Fixed-time and Actuated controllers
│   │   ├── evaluation/              evaluation protocol, tables, figures, convergence
│   │   ├── xai/                     SHAP, surrogate tree, counterfactuals, explanations
│   │   └── server/                  FastAPI backend and static export for the website
│   ├── web/                         Next.js website
│   ├── models/                      trained weights
│   ├── results/                     evaluation CSVs, tables, figures, XAI outputs
│   ├── tests/                       end-to-end smoke test
│   └── main.py                      command line: train, evaluate, plots, explain, demo, serve
├── docs/                            Markdown sources of every report and study guide, PDF build scripts
├── Phase 1 - Project Description/   approved proposal
├── Phase 2 - Implementation/        implementation report and demonstration screenshots
├── Phase 3 - Final System/          final report
└── Team Study Guides/               one study guide per team member
```

## Quick start

```bash
cd code
python -m venv ../.venv && source ../.venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python tests/test_smoke.py
python main.py demo --method MAPPO --scenario incident
```

Website:

```bash
cd code/web && pnpm install && pnpm dev
```

Full instructions are in [`code/README.md`](code/README.md). Rebuild every PDF with `python docs/build_pdfs.py`.

## Team

| Member | Part |
|---|---|
| Mahmoud Gamal Talaat | Traffic environment and MDP |
| Yahia Khaled Zidan | RL technique 1: Independent Double DQN |
| Mohamed Ibrahim Omar | RL technique 2: MAPPO |
| Mariam Mohamed Ali El-Naqeeb | Agent coordination and baselines |
| Maram Mahmoud Taha | Evaluation, experiments and backend |
| Dai Abdelhamid Gebril | Explainable AI |
