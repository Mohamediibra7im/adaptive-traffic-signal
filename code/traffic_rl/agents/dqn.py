"""RL technique 1 - Independent Deep Q-Network (IDQN).

Every intersection owns a separate Q-network and replay buffer and learns from its own
local observation and reward only (the other agents are treated as part of the environment).

Ingredients (Mnih et al. 2015 + Double DQN, van Hasselt et al. 2016):
  * Q(s, .; theta): MLP state -> one Q-value per green phase
  * experience replay buffer (breaks correlation between consecutive samples)
  * target network theta^- updated softly (stabilises the bootstrap target)
  * Double-DQN target:  y = r + gamma * Q_target(s', argmax_a Q(s', a))
  * epsilon-greedy exploration with linear decay
  * Huber loss, Adam optimiser, gradient clipping
"""
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class DQNConfig:
    gamma: float = 0.95
    lr: float = 5e-4
    batch_size: int = 64
    buffer_size: int = 50_000
    learning_starts: int = 500
    tau: float = 0.01            # soft target update rate
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay_steps: int = 18_000  # decisions per agent until eps reaches eps_end (~50 episodes)
    hidden: int = 128


def mlp(inp, out, hidden):
    return nn.Sequential(nn.Linear(inp, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, out))


class ReplayBuffer:
    def __init__(self, size, obs_dim):
        self.s = np.zeros((size, obs_dim), np.float32)
        self.s2 = np.zeros((size, obs_dim), np.float32)
        self.a = np.zeros(size, np.int64)
        self.r = np.zeros(size, np.float32)
        self.d = np.zeros(size, np.float32)
        self.size, self.ptr, self.full = size, 0, False

    def add(self, s, a, r, s2, d):
        i = self.ptr
        self.s[i], self.a[i], self.r[i], self.s2[i], self.d[i] = s, a, r, s2, d
        self.ptr = (i + 1) % self.size
        self.full = self.full or self.ptr == 0

    def __len__(self):
        return self.size if self.full else self.ptr

    def sample(self, n):
        idx = np.random.randint(0, len(self), n)
        t = lambda x: torch.as_tensor(x[idx])
        return t(self.s), t(self.a), t(self.r), t(self.s2), t(self.d)


class DQNAgent:
    """One learner = one intersection."""

    def __init__(self, obs_dim, n_actions, cfg: DQNConfig):
        self.cfg, self.n_actions = cfg, n_actions
        self.q = mlp(obs_dim, n_actions, cfg.hidden)
        self.q_target = mlp(obs_dim, n_actions, cfg.hidden)
        self.q_target.load_state_dict(self.q.state_dict())
        self.opt = torch.optim.Adam(self.q.parameters(), lr=cfg.lr)
        self.buffer = ReplayBuffer(cfg.buffer_size, obs_dim)
        self.steps = 0

    def epsilon(self):
        frac = min(self.steps / self.cfg.eps_decay_steps, 1.0)
        return self.cfg.eps_start + frac * (self.cfg.eps_end - self.cfg.eps_start)

    def act(self, obs, greedy=False):
        if not greedy and np.random.rand() < self.epsilon():
            return np.random.randint(self.n_actions)
        with torch.no_grad():
            return int(self.q(torch.as_tensor(obs).unsqueeze(0)).argmax(1).item())

    def learn(self):
        self.steps += 1
        if len(self.buffer) < self.cfg.learning_starts:
            return None
        s, a, r, s2, d = self.buffer.sample(self.cfg.batch_size)
        q = self.q(s).gather(1, a.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            a2 = self.q(s2).argmax(1, keepdim=True)                     # online net picks the action
            y = r + self.cfg.gamma * (1 - d) * self.q_target(s2).gather(1, a2).squeeze(1)  # target net evaluates it
        loss = F.smooth_l1_loss(q, y)
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), 10.0)
        self.opt.step()
        with torch.no_grad():  # soft update: theta^- <- tau*theta + (1-tau)*theta^-
            for p, pt in zip(self.q.parameters(), self.q_target.parameters()):
                pt.mul_(1 - self.cfg.tau).add_(self.cfg.tau * p)
        return float(loss)


class IDQN:
    """Container of independent DQN agents with the common act(obs) interface."""
    name = "IDQN"

    def __init__(self, agent_ids, obs_dim, n_actions, cfg=None):
        self.cfg = cfg or DQNConfig()
        self.agents = {a: DQNAgent(obs_dim, n_actions, self.cfg) for a in agent_ids}

    def reset(self):
        pass

    def act(self, obs, greedy=True):
        return {a: ag.act(obs[a], greedy) for a, ag in self.agents.items()}

    def q_values(self, agent_id, obs_batch):
        """Q-values for XAI (numpy in, numpy out)."""
        with torch.no_grad():
            return self.agents[agent_id].q(torch.as_tensor(np.asarray(obs_batch, np.float32))).numpy()

    def save(self, path):
        torch.save({a: ag.q.state_dict() for a, ag in self.agents.items()}, path)

    def load(self, path):
        for a, sd in torch.load(path).items():
            self.agents[a].q.load_state_dict(sd)
        return self


def train_idqn(env, episodes, cfg=None, log=print, ckpt=None):
    """Train IDQN; returns the controller and a per-episode history."""
    ctrl = IDQN(env.agent_ids, env.obs_dim, env.n_actions, cfg)
    history = []
    for ep in range(episodes):
        obs = env.reset(seed=ep)
        done, losses = False, []
        while not done:
            actions = ctrl.act(obs, greedy=False)
            obs2, rew, done, _ = env.step(actions)
            for a, ag in ctrl.agents.items():
                # time-limit end is a truncation, not a terminal state -> keep bootstrapping (d=0)
                ag.buffer.add(obs[a], actions[a], rew[a], obs2[a], 0.0)
                loss = ag.learn()
                if loss is not None:
                    losses.append(loss)
            obs = obs2
        m = env.episode_metrics()
        m.update(episode=ep, epsilon=ctrl.agents[env.agent_ids[0]].epsilon(),
                 loss=float(np.mean(losses)) if losses else None)
        history.append(m)
        log(f"[IDQN] ep {ep:3d} {m['scenario']:9s} R={m['cumulative_reward']:9.1f} "
            f"wait={m['avg_waiting_time']:6.1f}s eps={m['epsilon']:.2f}")
        if ckpt and (ep + 1) % 20 == 0:
            ckpt(ctrl, history)
    return ctrl, history
