"""Smoke test: scenarios are valid SUMO input and the environment / controllers run end to end.

Run:  python -m pytest tests  (or simply: python tests/test_smoke.py)
"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from traffic_rl.agents.baselines import Actuated, FixedTime  # noqa: E402
from traffic_rl.agents.dqn import IDQN  # noqa: E402
from traffic_rl.agents.ppo import MAPPO  # noqa: E402
from traffic_rl.env.scenarios import SCENARIOS, write_routes  # noqa: E402
from traffic_rl.env.traffic_env import TrafficEnv  # noqa: E402


def test_routes():
    out = Path(tempfile.mkdtemp())
    for sc in SCENARIOS:
        text = Path(write_routes(sc, 0, 600, out)).read_text()
        assert text.count("<flow") > 0
        assert ('id="incident"' in text) == (sc == "incident")


def test_env_and_controllers():
    env = TrafficEnv(scenario="peak", comm=True, episode_seconds=120)
    for ctrl in (FixedTime(env), Actuated(env), MAPPO(env.agent_ids, env.obs_dim, 4)):
        obs = env.reset(seed=1)
        assert set(obs) == set(env.agent_ids) and all(o.shape == (env.obs_dim,) for o in obs.values())
        assert all(0.0 <= v <= 1.0 for o in obs.values() for v in o)
        done = False
        while not done:
            obs, rew, done, info = env.step(ctrl.act(obs))
        m = env.episode_metrics()
        assert m["throughput"] > 0 and m["avg_waiting_time"] >= 0
    q = IDQN(env.agent_ids, 14, 4)
    assert set(q.act({a: o[:14] for a, o in obs.items()})) == set(env.agent_ids)


if __name__ == "__main__":
    test_routes()
    test_env_and_controllers()
    print("all smoke tests passed")
