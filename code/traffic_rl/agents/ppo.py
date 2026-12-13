"""RL technique 2 - Multi-Agent PPO (MAPPO) with centralised critic.

"Centralised training, decentralised execution" (CTDE, Yu et al. 2022):
  * Actor  pi(a | o_i, id_i)  - ONE policy network shared by all intersections (parameter
           sharing). Input: the agent's local observation (+ neighbour queues when comm is on)
           and a one-hot agent id. At execution time each light only needs its own input.
  * Critic V(s, id_i)         - sees the GLOBAL state (all agents' observations concatenated).
           Only used during training to compute advantages, so it can cheat with global info.

PPO update (Schulman et al. 2017):
  ratio   = pi_new(a|o) / pi_old(a|o)
  L_clip  = E[min(ratio * A, clip(ratio, 1-eps, 1+eps) * A)]   (stops too-large policy steps)
  loss    = -L_clip + c_v * (V - R)^2 - c_e * entropy
Advantages A come from Generalised Advantage Estimation (GAE-lambda).
"""
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical


@dataclass
class PPOConfig:
    gamma: float = 0.95
    lam: float = 0.95          # GAE lambda
    lr: float = 3e-4
    clip: float = 0.2
    epochs: int = 8
    minibatch: int = 256
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    reward_scale: float = 0.1  # keeps value targets around O(10)
    hidden: int = 128


def mlp(inp, out, hidden):
    return nn.Sequential(nn.Linear(inp, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, out))


class MAPPO(nn.Module):
    name = "MAPPO"

    def __init__(self, agent_ids, obs_dim, n_actions, cfg=None):
        super().__init__()
        self.cfg = cfg or PPOConfig()
        self.agent_ids, self.n = list(agent_ids), len(agent_ids)
        self.obs_dim = obs_dim
        self.actor = mlp(obs_dim + self.n, n_actions, self.cfg.hidden)
        self.critic = mlp(obs_dim * self.n + self.n, 1, self.cfg.hidden)
        self.opt = torch.optim.Adam(self.parameters(), lr=self.cfg.lr)
        self.eye = torch.eye(self.n)

    # ---------------------------------------------------------------- inputs
    def _actor_in(self, obs):  # obs: dict -> [n, obs_dim + n]
        o = torch.as_tensor(np.stack([obs[a] for a in self.agent_ids]))
        return torch.cat([o, self.eye], 1)

    def _critic_in(self, obs):  # global state repeated for each agent + its id
        g = torch.as_tensor(np.concatenate([obs[a] for a in self.agent_ids])).repeat(self.n, 1)
        return torch.cat([g, self.eye], 1)

    # ---------------------------------------------------------------- acting
    def reset(self):
        pass

    def act(self, obs, greedy=True):
        with torch.no_grad():
            logits = self.actor(self._actor_in(obs))
            a = logits.argmax(1) if greedy else Categorical(logits=logits).sample()
        return {ag: int(a[i]) for i, ag in enumerate(self.agent_ids)}

    def action_probs(self, agent_id, obs_batch):
        """pi(.|o) for XAI: numpy [B, obs_dim] -> numpy [B, n_actions]."""
        i = self.agent_ids.index(agent_id)
        o = torch.as_tensor(np.asarray(obs_batch, np.float32))
        x = torch.cat([o, self.eye[i].repeat(len(o), 1)], 1)
        with torch.no_grad():
            return torch.softmax(self.actor(x), 1).numpy()

    def save(self, path):
        torch.save(self.state_dict(), path)

    def load(self, path):
        self.load_state_dict(torch.load(path))
        return self

    # ---------------------------------------------------------------- learning
    def update(self, buf):
        cfg = self.cfg
        x_a, x_c = torch.cat(buf["xa"]), torch.cat(buf["xc"])
        acts, old_logp = torch.cat(buf["a"]), torch.cat(buf["logp"])
        values = torch.stack(buf["v"])                    # [T, n]
        rewards = torch.as_tensor(np.array(buf["r"]), dtype=torch.float32) * cfg.reward_scale  # [T, n]
        with torch.no_grad():
            last_v = self.critic(buf["last_xc"]).squeeze(1)
        # GAE (episode ends by time limit -> bootstrap from the last value)
        T = len(rewards)
        adv = torch.zeros_like(rewards)
        gae = torch.zeros(self.n)
        for t in reversed(range(T)):
            nv = last_v if t == T - 1 else values[t + 1]
            delta = rewards[t] + cfg.gamma * nv - values[t]
            gae = delta + cfg.gamma * cfg.lam * gae
            adv[t] = gae
        ret = (adv + values).flatten()
        adv = adv.flatten()
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        N, stats = len(acts), []
        for _ in range(cfg.epochs):
            for idx in torch.randperm(N).split(cfg.minibatch):
                dist = Categorical(logits=self.actor(x_a[idx]))
                logp = dist.log_prob(acts[idx])
                ratio = torch.exp(logp - old_logp[idx])
                s1, s2 = ratio * adv[idx], torch.clamp(ratio, 1 - cfg.clip, 1 + cfg.clip) * adv[idx]
                pg_loss = -torch.min(s1, s2).mean()
                v_loss = (self.critic(x_c[idx]).squeeze(1) - ret[idx]).pow(2).mean()
                ent = dist.entropy().mean()
                loss = pg_loss + cfg.vf_coef * v_loss - cfg.ent_coef * ent
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.parameters(), cfg.max_grad_norm)
                self.opt.step()
                stats.append((pg_loss.item(), v_loss.item(), ent.item()))
        return np.mean(stats, 0)


def train_mappo(env, episodes, cfg=None, log=print, name="MAPPO", ckpt=None):
    ctrl = MAPPO(env.agent_ids, env.obs_dim, env.n_actions, cfg)
    history = []
    for ep in range(episodes):
        obs = env.reset(seed=ep)
        buf = {k: [] for k in ("xa", "xc", "a", "logp", "v", "r")}
        done = False
        while not done:
            xa, xc = ctrl._actor_in(obs), ctrl._critic_in(obs)
            with torch.no_grad():
                dist = Categorical(logits=ctrl.actor(xa))
                a = dist.sample()
                v = ctrl.critic(xc).squeeze(1)
            obs, rew, done, _ = env.step({ag: int(a[i]) for i, ag in enumerate(ctrl.agent_ids)})
            buf["xa"].append(xa); buf["xc"].append(xc); buf["a"].append(a)
            buf["logp"].append(dist.log_prob(a)); buf["v"].append(v)
            buf["r"].append([rew[ag] for ag in ctrl.agent_ids])
        buf["last_xc"] = ctrl._critic_in(obs)
        pg, vl, ent = ctrl.update(buf)
        m = env.episode_metrics()
        m.update(episode=ep, policy_loss=float(pg), value_loss=float(vl), entropy=float(ent))
        history.append(m)
        log(f"[{name}] ep {ep:3d} {m['scenario']:9s} R={m['cumulative_reward']:9.1f} "
            f"wait={m['avg_waiting_time']:6.1f}s H={ent:.2f}")
        if ckpt and (ep + 1) % 20 == 0:
            ckpt(ctrl, history)
    return ctrl, history
