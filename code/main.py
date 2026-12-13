"""Command line entry point.

  python main.py train --algo dqn                 # Independent DQN (local observations)
  python main.py train --algo ppo                 # MAPPO with neighbour communication + cooperative reward
  python main.py train --algo ppo --no-comm       # MAPPO ablation without communication
  python main.py evaluate                         # all controllers x all scenarios x 3 seeds
  python main.py plots                            # figures in results/figures
  python main.py explain                          # XAI: SHAP, decision-tree surrogate, counterfactuals
  python main.py demo --method MAPPO --scenario incident   # step-by-step explained decisions in the terminal
  python main.py export-web                       # JSON for the Next.js dashboard
  python main.py serve                            # FastAPI backend for the GUI (port 8000)
"""
import argparse
import json
import time

import pandas as pd
import torch

torch.set_num_threads(2)  # several trainings run in parallel on the CPU


def cmd_train(args):
    from traffic_rl.env.traffic_env import TrafficEnv
    from traffic_rl.evaluation.evaluate import MODELS, RESULTS
    MODELS.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    t0 = time.time()
    name = "idqn" if args.algo == "dqn" else ("mappo_nocomm" if args.no_comm else "mappo")

    def save(ctrl, hist):  # called every 20 episodes and at the end
        ctrl.save(MODELS / f"{name}.pt")
        df = pd.DataFrame(hist)
        df["wall_time_s"] = time.time() - t0
        df.to_csv(RESULTS / f"train_{name}.csv", index=False)

    if args.algo == "dqn":
        from traffic_rl.agents.dqn import train_idqn
        env = TrafficEnv(scenario="mixed", comm=False, episode_seconds=args.seconds)
        ctrl, hist = train_idqn(env, args.episodes, ckpt=save)
    else:
        from traffic_rl.agents.ppo import train_mappo
        comm = not args.no_comm
        env = TrafficEnv(scenario="mixed", comm=comm, coop_reward=0.5 if comm else 0.0, episode_seconds=args.seconds)
        ctrl, hist = train_mappo(env, args.episodes, name=name.upper(), ckpt=save)
    save(ctrl, hist)
    print(f"saved models/{name}.pt and results/train_{name}.csv in {time.time() - t0:.0f}s")


def cmd_evaluate(args):
    from traffic_rl.evaluation.evaluate import evaluate_all
    from traffic_rl.evaluation.evaluate import METHODS
    evaluate_all(seeds=tuple(range(1000, 1000 + args.seeds)), seconds=args.seconds, methods=args.methods or METHODS)


def cmd_plots(args):
    from traffic_rl.evaluation.plots import make_all
    make_all()


def cmd_explain(args):
    from traffic_rl.xai.explain import run_all
    run_all(scenario=args.scenario, seed=args.seed)


def cmd_demo(args):
    from traffic_rl.xai.explain import demo
    demo(args.method, args.scenario, args.seed, args.steps)


def cmd_export(args):
    from traffic_rl.server.export import export_all
    export_all()


def cmd_serve(args):
    import uvicorn
    uvicorn.run("traffic_rl.server.api:app", host="0.0.0.0", port=args.port)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Intelligent Adaptive Traffic Signal Control (MARL + XAI)")
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train"); t.add_argument("--algo", choices=["dqn", "ppo"], required=True)
    t.add_argument("--episodes", type=int, default=60); t.add_argument("--seconds", type=int, default=1800)
    t.add_argument("--no-comm", action="store_true"); t.set_defaults(fn=cmd_train)
    e = sub.add_parser("evaluate"); e.add_argument("--seeds", type=int, default=3)
    e.add_argument("--seconds", type=int, default=3600)
    e.add_argument("--methods", nargs="*", help="subset of controllers, e.g. --methods IDQN MAPPO"); e.set_defaults(fn=cmd_evaluate)
    sub.add_parser("plots").set_defaults(fn=cmd_plots)
    x = sub.add_parser("explain"); x.add_argument("--scenario", default="peak"); x.add_argument("--seed", type=int, default=2000)
    x.set_defaults(fn=cmd_explain)
    d = sub.add_parser("demo"); d.add_argument("--method", default="MAPPO"); d.add_argument("--scenario", default="peak")
    d.add_argument("--seed", type=int, default=3000); d.add_argument("--steps", type=int, default=40); d.set_defaults(fn=cmd_demo)
    sub.add_parser("export-web").set_defaults(fn=cmd_export)
    s = sub.add_parser("serve"); s.add_argument("--port", type=int, default=8000); s.set_defaults(fn=cmd_serve)
    a = p.parse_args()
    a.fn(a)
