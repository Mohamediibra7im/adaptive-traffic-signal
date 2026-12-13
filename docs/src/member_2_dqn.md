<div class="cover">
<div class="kicker">Study guide, Member 2</div>
<h1>RL Technique 1: Independent Double DQN</h1>
<p class="sub">Value-based, off-policy deep reinforcement learning for four traffic lights that learn side by side: theory, code walk-through, design choices and discussion questions.</p>
<div class="meta">Maram Mahmoud Taha</div>
</div>

<div class="pagebreak"></div>

## Your part in one paragraph

You own the first reinforcement-learning algorithm of the project: **Independent Double DQN (IDQN)**, implemented in `code/traffic_rl/agents/dqn.py`. Each of the four intersections gets its own Q-network, its own target network, its own replay buffer and its own optimiser. Every 5 simulated seconds each agent looks at its 14 local features (current phase, whether it may switch, elapsed green, queue and waiting time per approach), estimates a Q-value for each of the 4 green phases and picks the best one, or a random one with probability epsilon during training. After every step it stores the transition in its replay buffer, samples a random mini-batch of 64 old transitions and does one gradient step towards the Double-DQN target. The agents never share weights, never exchange messages and are rewarded only for their own queues, so each one treats the other three as part of the environment. It was trained for 100 episodes on the `mixed` curriculum, saved to `models/idqn.pt`, evaluated greedily through `LocalView`, and its Q-values feed the XAI module and the website's "Q-value per phase" panel.

<div class="box key" markdown="1">
**What you must be able to do in the discussion**

- [ ] Derive the Bellman equation and Q-learning update; say why a network replaces the table.
- [ ] Explain overestimation bias and point at the Double DQN fix (`dqn.py` lines 93-94).
- [ ] Explain the replay buffer: random sampling, off-policy reuse.
- [ ] Explain the soft target update with tau = 0.01 and compare it with a hard copy every N steps.
- [ ] Explain why Huber loss (`smooth_l1_loss`) is used instead of MSE.
- [ ] Compute the effective horizon of gamma = 0.95: about 20 decisions, about 100 simulated seconds.
- [ ] Compute the epsilon schedule: 1.0 to 0.05 over 18000 decisions, about 50 training episodes of about 360 decisions.
- [ ] Draw the network (14-128-128-4, ReLU) and state lr, batch, buffer, warm-up, clip.
- [ ] Explain why "independent" learning is non-stationary, why it still works here and what can go wrong.
- [ ] Say honestly that there is no action mask in `dqn.py`; the minimum green is enforced by SUMO-RL and signalled by the `can_switch` feature.
- [ ] Explain checkpointing every 20 episodes and how `load_controller` and `LocalView` run IDQN on the 18-feature evaluation environment.
- [ ] State openly that IDQN had 100 episodes and MAPPO 300, why, and that the fair comparison uses `wait_at_ep100`.
- [ ] Compare IDQN and MAPPO on six axes: value vs policy, off vs on-policy, sample efficiency, stability, exploration, credit assignment.
</div>

{{file:docs/src/_system_overview.md}}

## Theory you need

### 1. From the MDP to Q-values

Each agent faces a Markov Decision Process: a state `s`, an action `a`, a reward `r` and a next state `s'`. The goal is to maximise the **discounted return**:

```
G_t = r_t + gamma * r_{t+1} + gamma^2 * r_{t+2} + ...
```

The **action-value function** of a policy pi is the expected return if we take action `a` in state `s` and then follow pi:

```
Q_pi(s, a) = E[ G_t | s_t = s, a_t = a, then follow pi ]
```

The best possible action-value function `Q*` satisfies the **Bellman optimality equation**:

```
Q*(s, a) = E[ r + gamma * max_a' Q*(s', a') ]
```

In words: the value of doing `a` now is the immediate reward plus the discounted value of acting optimally afterwards. Knowing `Q*`, the optimal policy is `argmax_a Q*(s, a)`: our agent computes four numbers and picks the largest.

### 2. Q-learning (tabular)

Q-learning turns the Bellman equation into an update rule. After one transition `(s, a, r, s')`:

```
target     y = r + gamma * max_a' Q(s', a')
TD error   delta = y - Q(s, a)
update     Q(s, a) <- Q(s, a) + alpha * delta
```

Q-learning is **off-policy**: the target uses the greedy `max`, not the action the behaviour policy takes next, so data from any (even old) exploring policy is usable. This is what allows a replay buffer.

### 3. Why a neural network (DQN)

Our state is 14 continuous numbers, so a table is impossible, and similar traffic situations should get similar values. A neural network `Q(s, a; theta)` maps the 14 features to 4 Q-values, and training becomes regression towards the target `y`.

Doing this naively is unstable because of the **deadly triad**: function approximation + bootstrapping (the target uses our own estimate) + off-policy data. DQN (Mnih et al. 2015) added two stabilisers:

1. **Experience replay**: store transitions and train on random mini-batches.
2. **Target network** `theta^-`: a slowly changing copy of the network used to compute the target, so the target does not move with every gradient step.

The DQN loss is:

```
y    = r + gamma * max_a' Q(s', a'; theta^-)
loss = L( Q(s, a; theta) - y )        L = Huber loss in our code
```

### 4. Overestimation bias and Double DQN

The `max` in the target is the problem. Q-estimates are noisy. Suppose the true values of all 4 phases are equal, but our estimates have random errors of plus or minus 1. The `max` will almost always pick an action whose error happened to be positive, so:

```
E[ max_a Q_hat(s', a) ]  >=  max_a E[ Q_hat(s', a) ] = max_a Q(s', a)
```

The target is systematically too high, and through bootstrapping the bias propagates. The agent becomes over-optimistic about phases it has rarely tried.

**Double DQN** (van Hasselt et al. 2016) separates **selecting** the best next action from **evaluating** it:

```
a*  = argmax_a' Q(s', a'; theta)          online network selects
y   = r + gamma * Q(s', a*; theta^-)       target network evaluates
```

The two networks have partly independent errors, so an action picked for a lucky error in the online net is usually not overrated by the target net. This reduces (not removes) the bias at no extra cost. In our code: lines 93-94 of `dqn.py`.

### 5. Experience replay: why it helps

- **Breaks correlation.** Consecutive 5-second states are almost identical. Training on them in order violates the i.i.d. assumption of SGD and makes the network overfit the current situation and forget the rest.
- **Reuses data.** SUMO steps are expensive; a stored transition can be sampled many times. This is legal only because Q-learning is off-policy.

### 6. Target network: soft vs hard update

A **hard update** copies `theta` into `theta^-` every C steps (the original DQN used C = 10000). Between copies the target is frozen, then it jumps. A **soft update** (Polyak averaging, used in our code) moves the target a little every step:

```
theta^- <- tau * theta + (1 - tau) * theta^-        tau = 0.01
```

The target is then an exponential moving average of the online network. With tau = 0.01 its memory is about `1 / tau = 100` updates, and the weight of an old online network halves after about 69 updates, since `0.99^69 = 0.5`. Each agent does one update per decision, so 100 updates is about 100 decisions, about 500 simulated seconds. Compared with a hard update there are no sudden jumps and no copy interval to tune.

### 7. Huber loss vs MSE

With TD error `delta = Q - y`:

```
MSE:    L = delta^2 / 2                       gradient = delta (unbounded)
Huber:  L = delta^2 / 2         if |delta| <= 1
        L = |delta| - 1/2       otherwise      gradient = clip(delta, -1, 1)
```

`F.smooth_l1_loss` with default beta = 1 is exactly this. Our rewards jump when a scenario becomes congested (surge, incident), and early Q-estimates are far off. With MSE one large TD error gives a huge gradient that can wreck the network; Huber is quadratic near zero and linear for large errors, so each sample's gradient is bounded. The gradient norm is also clipped to 10.

### 8. The discount factor gamma = 0.95 and the effective horizon

A common rule of thumb: the effective horizon is `1 / (1 - gamma)` steps.

```
1 / (1 - 0.95) = 20 decisions
20 decisions x 5 s = 100 s of simulated traffic
```

Also `0.95^14 = 0.49` (a reward 70 s ahead counts half) and `0.95^60 = 0.05` (5 minutes ahead is almost ignored). This matches the time over which one phase decision affects the queues: one or two signal cycles. MAPPO uses the same gamma, so both optimise the same objective.

Since rewards are never positive, true Q-values are negative (a constant reward `r` gives `Q = 20 r`), which is why the website panel shows negative numbers.

### 9. Epsilon-greedy with linear decay

```
epsilon(t) = 1.0 + min(t / 18000, 1) * (0.05 - 1.0)
```

The agent starts fully random, which fills the buffer with diverse data. A training episode is 1800 s / 5 s, about 360 decisions per agent, so epsilon reaches its floor after about 50 episodes (the comment in `DQNConfig` says "~50 episodes"). With 100 episodes, the first half is the exploration phase and the second half is exploitation with 5% random actions. Note that `t` is counted per agent in `learn()`, and the counter also runs during the 500-step warm-up.

A multi-agent detail: at epsilon = 0.05 each agent explores independently, so the chance that at least one of the four agents is acting randomly in a given step is `1 - 0.95^4 = 0.185`. Each agent constantly sees some random behaviour from its neighbours, which is part of the non-stationarity discussed next.

### 10. Independent learning and non-stationarity

In IDQN each agent learns `Q_i(o_i, a_i)` as if alone; the other three are folded into the environment. But they are learning too, so the same local state and action lead to different outcomes in episode 10 than in episode 80. The environment is **non-stationary** and Q-learning's convergence guarantee no longer holds.

**Why it still works reasonably here:**

- The coupling is weak and local. Each agent's reward is measured on its own incoming lanes, and most of it is decided by its own phase choice. Neighbours only matter through the cars they release towards it.
- The neighbours' influence is partly visible: it shows up in the agent's own queues and waits, which are in the observation.
- The others change slowly: small learning rate (5e-4), soft target, and epsilon fixed at 0.05 after about 50 episodes, so in the second half the "environment" is close to stationary.
- Independent learners are a standard baseline in traffic-signal control, and the junctions are symmetric.

**The risks:**

- **Stale replay data.** The buffer holds 50,000 transitions per agent, but 100 episodes produce only about 36,000, so nothing is overwritten: late batches still contain episode-1 transitions, when all neighbours acted randomly.
- **No convergence guarantee**: policies can oscillate as agents adapt to each other.
- **Credit assignment**: an agent is not punished for spill-back it causes at the next junction, because that cost lands in the neighbour's reward. Green waves are hard to discover.
- **Exploration noise from others**: see the 18.5% figure above.

Fixes from the literature: fingerprints (add the training iteration and epsilon to the observation, Foerster et al. 2017), a smaller buffer, communication, a cooperative reward, or value decomposition (VDN, QMIX). MAPPO and Member 4's communication are meant to address the coordination side.

## Deep dive into the code

### The configuration and the network (`code/traffic_rl/agents/dqn.py`, lines 22-37)

```python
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
```

- `DQNConfig`: all hyperparameters with defaults. `main.py` passes no config, so these defaults are exactly what was trained.
- `mlp(...)`: two hidden layers of 128 ReLU units; `inp = 14`, `out = 4`. No output activation, because Q-values are unbounded (here negative).
- Parameter count per network: `14x128+128 = 1,920`, `128x128+128 = 16,512`, `128x4+4 = 516`, total **18,948**. There are 4 online and 4 target networks.

### The replay buffer (lines 40-61)

```python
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
```

- Lines 42-46: five pre-allocated NumPy arrays (state, next state, action, reward, done), fixed memory and fast indexing.
- Lines 49-56: a **circular buffer**: `ptr` wraps around so the oldest entry is overwritten first; `__len__` is the number stored.
- Lines 58-61: **uniform random sampling with replacement**, converted to tensors. The random indices break the time correlation.

### The agent: initialisation, epsilon and acting (lines 64-84)

```python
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
```

- Lines 69-71: online net `q` and target net `q_target`, the target starting as an exact copy.
- Line 72: Adam optimises **only the online network**. The target is never trained by gradients, only by the soft update.
- Line 73: every agent has **its own buffer**: this is the "independent" part.
- Lines 76-78: the linear epsilon schedule from the theory section.
- Lines 80-84: epsilon-greedy. With `greedy=True` (evaluation) the action is always the argmax of the 4 Q-values.

### The learning step: Double DQN (lines 86-103)

```python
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
```

- Line 87: count one decision (this counter drives epsilon).
- Lines 88-89: **warm-up**: no learning until the buffer has 500 transitions (about 1.4 episodes).
- Line 90: sample 64 random transitions.
- Line 91: `gather` picks `Q(s, a; theta)` for the action actually taken.
- Line 92: the target is a fixed label, so no gradients flow through it.
- Line 93: **Double DQN step 1**: the online network chooses the best next action `a2`.
- Line 94: **Double DQN step 2**: the target network evaluates that action. `(1 - d)` would cut the bootstrap at a true terminal state; in our training `d` is always 0 (see `train_idqn`).
- Line 95: Huber loss between prediction and target, averaged over the batch.
- Lines 96-99: backward pass, gradient norm clipped to 10, Adam step.
- Lines 100-102: **soft target update** in place for every weight tensor.

### The IDQN container (lines 106-131)

```python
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
```

- Line 112: a dictionary from agent id (`1`, `2`, `5`, `6`) to a fully separate `DQNAgent`. No weights are shared.
- Lines 114-118: the **common controller interface** (`reset()`, `act(obs)`). The default is `greedy=True`, so evaluation is deterministic; training passes `greedy=False`.
- Lines 120-123: `q_values` maps a batch `[B, 14]` to a NumPy array `[B, 4]`: the hook for XAI, which calls the model on many perturbed states.
- Lines 125-126: the checkpoint is one file containing a dictionary `{agent_id: online network weights}`. Target networks, optimiser state and buffers are **not** saved.
- Lines 128-131: `load` restores each agent and returns `self`, so `IDQN(...).load(path)` chains.

### The training loop (lines 134-159)

```python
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
```

- Line 136: `env.obs_dim` is 14 here because `main.py` builds the env with `comm=False`.
- Line 139: episode `ep` uses seed `ep`, which also picks the scenario under `mixed`. Evaluation uses seeds 1000-1002, never seen in training.
- Lines 142-143: all four agents act at once (exploring), then SUMO advances 5 s.
- Lines 144-149: for every agent, store its own transition with its **own local reward** and do **one gradient update**. So each environment step costs 4 updates; one episode costs about 4 x 360 = 1,440 updates.
- Lines 145-146: done is always `0.0`. The 1800 s limit is a truncation: traffic would continue, so we keep bootstrapping. `d = 1` would teach that the episode end is free of future queues.
- Lines 151-156: episode KPIs plus epsilon and mean loss are logged.
- Lines 157-158: every 20 episodes the `ckpt` callback from `main.py` is called.

### Launching and checkpointing (`code/main.py`, lines 28-46)

```python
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
```

- Lines 31-35: the checkpoint writes `models/idqn.pt` (overwritten each time, so it always holds the **latest** model, not the best one) and the whole history so far to `results/train_idqn.csv`. The column `wall_time_s` is the elapsed time at the moment of saving, written into every row.
- Line 39: `mixed` scenarios, `comm=False` (14 features), no cooperative reward, 1800 s episodes by default.
- Line 46: a final save after training. For 100 episodes the last periodic checkpoint (episode 99) and the final save write the same model.

Checkpointing every 20 episodes protects against crashes. The checkpoint is enough to **evaluate** (only the online net is needed for greedy action) but not to **resume** training exactly, because epsilon's step counter, the target nets, the Adam moments and the buffer are lost.

### Minimum green: there is no action mask

There is no masking code in `dqn.py`. `act()` takes the argmax over all 4 actions even when a switch is not allowed. The safety rule is enforced one layer below, by SUMO-RL (`.venv/lib/python3.12/site-packages/sumo_rl/environment/traffic_signal.py`, lines 164-177, library code, not ours):

```python
        new_phase = int(new_phase)
        if self.green_phase == new_phase or self.time_since_last_phase_change < self.yellow_time + self.min_green:
            # self.sumo.trafficlight.setPhase(self.id, self.green_phase)
            self.sumo.trafficlight.setRedYellowGreenState(self.id, self.all_phases[self.green_phase].state)
            self.next_action_time = self.env.sim_step + self.delta_time
        else:
            # self.sumo.trafficlight.setPhase(self.id, self.yellow_dict[(self.green_phase, new_phase)])  # turns yellow
            self.sumo.trafficlight.setRedYellowGreenState(
                self.id, self.all_phases[self.yellow_dict[(self.green_phase, new_phase)]].state
            )
            self.green_phase = new_phase
            self.next_action_time = self.env.sim_step + self.delta_time
            self.is_yellow = True
            self.time_since_last_phase_change = 0
```

- If the request equals the current phase, **or** fewer than `3 + 10 = 13 s` have passed since the last change, it is silently ignored.
- Otherwise a yellow is inserted and the timer resets. With 5 s decisions, the earliest switch is the third decision after the previous one (15 s >= 13 s).

The agent knows about this through the observation (`code/traffic_rl/env/traffic_env.py`, line 61):

```python
        can_switch = [1.0 if ts.time_since_last_phase_change >= ts.min_green + ts.yellow_time else 0.0]
```

When `can_switch = 0` all 4 actions have the same effect, so the network can learn equal Q-values for them. The buffer stores the **requested** action; that is harmless (the outcome equals "keep") but less informative. Note also that `max_green=60` is passed to SUMO-RL but never checked by `set_next_phase`, so the agent alone ends long greens. `TrafficEnv.step` (line 197) counts only allowed switches.

### Evaluation: `LocalView` and `load_controller` (`code/traffic_rl/evaluation/evaluate.py`, lines 27-60)

```python
N_LOCAL = 14  # features without neighbour communication

METHODS = ["Fixed-time", "Actuated", "IDQN", "MAPPO-noComm", "MAPPO"]


class LocalView:
    """Feeds only the local part of the observation to a controller trained without communication."""

    def __init__(self, ctrl):
        self.ctrl, self.name = ctrl, ctrl.name

    def reset(self):
        self.ctrl.reset()

    def act(self, obs):
        return self.ctrl.act({a: o[:N_LOCAL] for a, o in obs.items()})


def load_controller(name, env):
    """Build a controller for an env created with comm=True."""
    ids, A = env.agent_ids, env.n_actions
    if name == "Fixed-time":
        return FixedTime(env)
    if name == "Actuated":
        return Actuated(env)
    if name == "IDQN":
        return LocalView(IDQN(ids, N_LOCAL, A).load(MODELS / "idqn.pt"))
```

- Evaluation runs **one** `comm=True` environment (18 features) for all five methods, so all see the same traffic.
- `LocalView.act` cuts each observation to `o[:14]`. This is correct because `TrafficEnv._augment` **appends** the neighbour features at the end.
- `IDQN(ids, N_LOCAL, A)` builds fresh 14-input networks; `.load(...)` fills them with the trained weights.
- `LocalView.act` calls `self.ctrl.act(...)` without `greedy`, so the default `greedy=True` applies: evaluation is deterministic, with no epsilon.

### Q-values in XAI and on the website

`code/traffic_rl/xai/explain.py`, lines 42-50:

```python
def policy_fn(ctrl, agent):
    """Return f(X) -> per-action scores (probabilities for MAPPO, Q-values for IDQN) on FULL observations."""
    inner = getattr(ctrl, "ctrl", ctrl)
    local = hasattr(ctrl, "ctrl")  # LocalView: model only sees the first N_LOCAL features
    def f(X):
        X = np.asarray(X, np.float32)
        X = X[:, :N_LOCAL] if local else X
        return inner.action_probs(agent, X) if hasattr(inner, "action_probs") else inner.q_values(agent, X)
    return f
```

- `inner` unwraps the `LocalView` to reach the `IDQN` object; the observation is cut to 14 features, the same way as in `LocalView`.
- IDQN has no `action_probs`, so the XAI gets **Q-values** from our `q_values`. SHAP then explains how much each feature pushed the Q-value of the chosen action; the surrogate tree learns to imitate the argmax; counterfactuals look for the smallest feature change that changes the argmax.
- `code/traffic_rl/server/api.py` line 111 stores `policy_fn(ctrl, a)(obs[a][None])[0]` as `d["scores"]` for every RL decision. The simulator page (`code/web/src/app/simulator/page.tsx`, lines 303-320) shows them as "Q-value per phase": bars **min-max normalised** across the 4 values (Q-values are not probabilities), raw value with 2 decimals, chosen phase highlighted.

Only the **differences** between phases matter: a large gap between best and second-best means a confident decision; four near-equal values (typical when `can_switch = 0`) mean the choice hardly matters.

## Hyperparameters

| Name | Value | Meaning | Why this value |
|---|---|---|---|
| `gamma` | 0.95 | discount factor | horizon about 20 decisions = 100 s, about one or two signal cycles; same as MAPPO for a fair comparison |
| `lr` | 5e-4 | Adam learning rate | standard DQN range (1e-4 to 1e-3); small enough to keep neighbours' behaviour slowly changing |
| `batch_size` | 64 | transitions per update | common default; enough to average noise, cheap enough to do 4 updates every step on CPU |
| `buffer_size` | 50,000 | replay capacity per agent | larger than the whole training run (about 36,000 transitions), so no experience is ever thrown away |
| `learning_starts` | 500 | warm-up before learning | about 1.4 episodes of random data, so the first batches are diverse |
| `tau` | 0.01 | soft target update rate | target memory about 100 updates; smooth, no jumps |
| `eps_start` | 1.0 | initial exploration | start fully random to fill the buffer with varied data |
| `eps_end` | 0.05 | final exploration | keep a little exploration because traffic and neighbours keep changing |
| `eps_decay_steps` | 18,000 | linear decay length | about 50 episodes: half the 100-episode budget explores, half exploits |
| `hidden` | 128 | units per hidden layer (2 layers, ReLU) | 14 inputs and 4 outputs is a small problem; about 19k parameters per net, fast on CPU |
| loss | Huber (`smooth_l1_loss`, beta 1) | regression loss on TD error | robust to large TD errors from congested scenarios |
| gradient clip | 10.0 (global norm) | max gradient size | second safety net against exploding updates |
| optimiser | Adam | adaptive step sizes | standard for DQN, little tuning needed |
| updates per step | 1 per agent | replay ratio | every SUMO step is expensive, so learn from each one |
| training episodes | 100 x 1800 s | budget actually run | limited by wall-clock: about 18 s per DQN episode on this machine (30 min / 100) |

## Design decisions and rejected alternatives

| Decision | What we did | Alternative | Why we did not use it |
|---|---|---|---|
| Algorithm | Double DQN | vanilla DQN | overestimation is free to reduce: we already have the target net; one line changes |
| Target update | soft, tau = 0.01 | hard copy every C steps | no jumps, one fewer schedule to tune |
| Loss | Huber | MSE | bounded gradient when rewards jump in surge/incident scenarios |
| Replay | uniform | prioritised replay (PER) | adds a sum-tree, importance weights and two more hyperparameters; in a non-stationary multi-agent setting it can also over-replay old, stale high-error transitions |
| Head | single Q head | dueling network (V + A streams) | kept simple; dueling is a good improvement here (see below) |
| Weights | one network per junction | parameter sharing (one net + agent id) | we wanted IDQN to be the clean "fully independent" technique and contrast it with MAPPO, which shares its actor |
| Inputs | 14 local features | 18 with neighbour queues | communication is studied with MAPPO vs MAPPO-noComm; IDQN is the no-interaction reference |
| Reward | own local reward | cooperative reward | same reason: IDQN is purely independent |
| Exploration | linear epsilon-greedy | Boltzmann, noisy nets, UCB | simplest, well understood, easy to explain and schedule |
| Return | 1-step TD | n-step returns | 1-step is exact for off-policy replay; n-step needs corrections |
| Min green | handled by SUMO-RL + `can_switch` | explicit action mask | works without extra code; masking is a listed improvement |
| Joint learning | independent learners | VDN / QMIX value decomposition | far more complex; MAPPO already represents the "centralised training" family |

## How your part connects to the neighbouring members

- **Member 1 (environment):** you depend on the 14-feature observation order, the 4-action meaning, the 5 s decision interval, the reward scale `-(queue + wait/100)/10` and the min-green rule. If Member 1 changed the observation order, `idqn.pt` would become useless.
- **Member 3 (MAPPO):** the other RL technique. Same environment, same gamma (0.95), same hidden size (128), same 20-episode checkpointing. You two jointly answer "comparison of the two techniques". MAPPO's MLP uses Tanh, ours ReLU.
- **Member 4 (communication and baselines):** IDQN is the opposite end of the coordination spectrum (no messages, no cooperative reward). The baselines are what IDQN must beat.
- **Member 5 (evaluation, backend):** loads IDQN through `load_controller` and `LocalView`, reads `results/train_idqn.csv`, computes `convergence.csv` (including `wait_at_ep100`), and serves the Q-values to the website.
- **Member 6 (XAI):** calls your `q_values` through `policy_fn` for SHAP, the surrogate tree and counterfactuals.

## Training budget: the honest facts

<div class="box warn" markdown="1">
**Say this openly before anyone asks.**

- IDQN was trained for **100 episodes**, MAPPO for **300 episodes**. The budgets are not equal.
- Reason: a DQN episode is slower. On this machine, with 3 trainings running in parallel, a DQN episode took about **18 s** of wall-clock time against about **10 s** for a PPO episode (total training time divided by episodes: 30 min / 100 and 52 min / 300). IDQN does one gradient update per agent per step (about 1,440 updates per episode, each with three forward passes of a 64-sample batch). MAPPO updates once per episode: about 1,440 samples, 8 epochs, mini-batches of 256, so about 48 gradient steps.
- So the fair comparison is the **equal-budget metric** `wait_at_ep100` in `results/convergence.csv`: the mean average waiting time over training episodes 90-99 of each method (`code/traffic_rl/evaluation/plots.py`, line 40). At that point both methods have seen the same number of episodes. Values: IDQN 37.2 s, MAPPO 38.5 s, MAPPO-noComm 83.9 s.
- Caveat: `wait_at_ep100` is measured during training, so IDQN still takes 5% random actions there and MAPPO samples from its stochastic policy. The greedy evaluation in `eval_results.csv` uses the final models (IDQN after 100 episodes, MAPPO after 300).
</div>

## IDQN vs MAPPO: the conceptual comparison

| Axis | IDQN (yours) | MAPPO (Member 3) |
|---|---|---|
| Family | value-based: learn Q, act greedily | policy-gradient: learn pi directly, plus a critic V |
| Data use | off-policy: replay buffer, each transition reused many times | on-policy: one episode of data, 8 epochs, then discarded |
| Sample efficiency | in theory higher per environment step (reuse); at episode 100 the two were level (37.2 s vs 38.5 s) | in theory lower per step, but much cheaper per step in compute |
| Compute per episode | about 1,440 small updates | about 48 larger updates |
| Stability tools | target net, Double DQN, Huber, grad clip 10 | clipped ratio (0.2), advantage normalisation, grad clip 0.5 |
| Exploration | epsilon-greedy, undirected, decays to 0.05 | stochastic softmax policy plus entropy bonus 0.01, state-dependent |
| Parameters | 4 separate networks | 1 shared actor (with one-hot agent id) + 1 centralised critic |
| Information | 14 local features | 18 features (neighbour queues) for the actor, all agents' observations for the critic |
| Credit assignment | own local reward only; neighbours are "environment" | cooperative reward (0.5 x neighbours) and a critic that sees the global state |
| Non-stationarity | full exposure, plus stale replay data | reduced: critic sees everyone, and on-policy data is always fresh |
| Output for XAI | Q-values (negative, unbounded) | probabilities (sum to 1) |

## Results

Read IDQN's results in two layers. First the training curve and `wait_at_ep100` in the convergence table, which is the only equal-budget comparison with MAPPO; remember that training episodes switch scenario at random, so the raw curve is noisy and the smoothed line matters. Then the greedy evaluation tables (4 scenarios x 3 seeds, 60-minute episodes), where IDQN should be compared first with Fixed-time and Actuated, and then with MAPPO, keeping the 100 vs 300 episode difference in mind.

{{file:code/results/results_snapshot.md}}

## Likely discussion questions with model answers

<div class="qa" markdown="1"><p class="q">Rubric: explain your first RL algorithm in two minutes.</p><div class="a" markdown="1">Our first algorithm is Independent Double DQN. Each of the four junctions has its own Q-network that maps 14 local traffic features to 4 Q-values, one per green phase. Every 5 seconds the agent picks the phase with the highest Q-value, or a random phase with probability epsilon, which decays linearly from 1 to 0.05 over 18,000 decisions. Every transition is stored in that agent's replay buffer of 50,000 entries; after each step the agent samples 64 random transitions and minimises the Huber loss between Q(s, a) and the Double-DQN target r + 0.95 times Q_target(s', argmax Q_online(s')). The target network follows the online network with a soft update, tau = 0.01. It is in `agents/dqn.py`, trained for 100 episodes on mixed scenarios.</div></div>

<div class="qa" markdown="1"><p class="q">Rubric: compare your two RL techniques.</p><div class="a" markdown="1">IDQN is value-based and off-policy; MAPPO is policy-gradient and on-policy. IDQN reuses data from a replay buffer, so in theory it learns more per simulated step (at equal budget, episode 100, the two were level: 37.2 s against 38.5 s), but it does many more gradient updates and is slower per episode (about 18 s vs 10 s here). MAPPO uses each episode once for 8 epochs, has a shared actor and a centralised critic that sees all junctions, plus neighbour communication and a cooperative reward, so in theory it handles coordination and non-stationarity better. In our results, though, IDQN was best overall (35.8 s, 21.8% less waiting than Fixed-time) and never gridlocked, while MAPPO was as good or slightly better in off_peak, peak and incident but gridlocked on surge seed 1001. IDQN explores with epsilon-greedy, MAPPO with a stochastic policy and an entropy bonus. Budgets were unequal (100 vs 300 episodes), so we compare at equal budget with `wait_at_ep100` and say so openly.</div></div>

<div class="qa" markdown="1"><p class="q">Write the Bellman optimality equation and explain each term.</p><div class="a" markdown="1">Q*(s, a) = E[r + gamma max_a' Q*(s', a')]. The value of taking action a in state s is the expected immediate reward plus the discounted value of the best action in the next state. Gamma = 0.95 says how much future rewards count. The expectation is over the random next state, here random car arrivals.</div></div>

<div class="qa" markdown="1"><p class="q">What is overestimation bias and how does Double DQN fix it?</p><div class="a" markdown="1">The target uses a max over noisy estimates, and the expected max of noisy numbers is larger than the max of their true values, so targets are biased upward and the bias propagates through bootstrapping. Double DQN lets the online network choose the next action and the target network evaluate it (lines 93-94). Their errors are partly independent, so a lucky overestimate in one is usually not repeated in the other.</div></div>

<div class="qa" markdown="1"><p class="q">Does Double DQN remove the bias completely?</p><div class="a" markdown="1">No. The online and target networks are related (the target is a moving average of the online one), so their errors are correlated. Double DQN reduces the bias; it can even slightly underestimate. It is a cheap improvement, not a guarantee.</div></div>

<div class="qa" markdown="1"><p class="q">Why do you need a replay buffer?</p><div class="a" markdown="1">Two reasons. Consecutive 5-second states are almost identical, so learning from them in order gives correlated gradients and the network overfits the current situation; random sampling breaks this. And SUMO steps are expensive, so reusing each transition many times is more sample-efficient. This reuse is valid because Q-learning is off-policy.</div></div>

<div class="qa" markdown="1"><p class="q">Why can PPO not use a replay buffer the same way?</p><div class="a" markdown="1">PPO is on-policy: its gradient is an expectation over actions from the current policy. Old data comes from a different policy, so it would bias the gradient unless corrected with importance weights. PPO's clipped ratio tolerates a few epochs on the same batch, but not data from many episodes ago.</div></div>

<div class="qa" markdown="1"><p class="q">How big is the buffer compared with your training run, and what does that imply?</p><div class="a" markdown="1">50,000 per agent. 100 episodes of about 360 decisions give about 36,000 transitions, so the buffer never fills and nothing is overwritten. Late batches still contain transitions from the first, fully random episodes. That keeps diversity, but in a multi-agent setting that data is stale, because the neighbours behaved differently back then. A smaller buffer is one thing I would test.</div></div>

<div class="qa" markdown="1"><p class="q">What does the target network do, and why a soft update?</p><div class="a" markdown="1">Without it the target would move with every gradient step and training could diverge. Our soft update sets theta_target = 0.01 theta + 0.99 theta_target every step: a moving average with a memory of about 100 updates. A hard update copies every C steps: frozen, then a jump. Soft is smoother and needs no copy interval.</div></div>

<div class="qa" markdown="1"><p class="q">Why Huber loss and not MSE?</p><div class="a" markdown="1">MSE's gradient grows linearly with the TD error. In surge or incident scenarios rewards drop sharply, and early Q-estimates are far off, so one transition could produce a huge update. Huber is quadratic for errors below 1 and linear above, so each sample's gradient is bounded by 1. We also clip the total gradient norm to 10.</div></div>

<div class="qa" markdown="1"><p class="q">What is the effective horizon of gamma = 0.95?</p><div class="a" markdown="1">1/(1 - 0.95) = 20 decisions, and one decision is 5 s, so about 100 seconds. A reward 14 steps ahead (70 s) counts half; one 5 minutes ahead counts about 5%. That is about one or two signal cycles, which is the time scale over which a phase decision affects the queues.</div></div>

<div class="qa" markdown="1"><p class="q">Why not gamma = 0.99?</p><div class="a" markdown="1">The horizon would be about 100 decisions, about 500 s. Q-values would be about five times larger and depend on traffic far in the future that the current phase barely influences, so targets would be noisier and learning slower. MAPPO uses 0.95 too, so both methods optimise the same objective.</div></div>

<div class="qa" markdown="1"><p class="q">Explain your epsilon schedule.</p><div class="a" markdown="1">Linear from 1.0 to 0.05 over 18,000 decisions per agent, then constant. One training episode is about 360 decisions, so the floor is reached after about 50 of the 100 episodes. The counter is incremented in `learn()`, once per decision, including the 500-step warm-up. We stop at 0.05, not 0, because scenarios and neighbours keep changing, so rarely used phases need occasional updates. Evaluation is fully greedy anyway.</div></div>

<div class="qa" markdown="1"><p class="q">Why "independent"? What problem does that create?</p><div class="a" markdown="1">Each agent has its own network, buffer and local reward and treats the other agents as part of the environment. Because the others are learning, the environment is non-stationary from each agent's view, so Q-learning's convergence guarantee no longer holds, old replay data becomes stale, and agents may not coordinate, for example one junction can flush cars into a congested neighbour without being punished.</div></div>

<div class="qa" markdown="1"><p class="q">Then why does IDQN still work here?</p><div class="a" markdown="1">The coupling is weak: each reward is measured on the agent's own incoming lanes and mostly depends on its own phase. The neighbours' effect shows up in the local queues it observes. The others change slowly (lr 5e-4, soft target, fixed epsilon after 50 episodes), so the environment is nearly stationary in the second half. And independent learners are a standard, competitive baseline in traffic-signal control. In our evaluation IDQN was in fact the best and most reliable controller overall.</div></div>

<div class="qa" markdown="1"><p class="q">How do you handle the minimum green time? Do you mask actions?</p><div class="a" markdown="1">There is no mask in `dqn.py`. SUMO-RL's `set_next_phase` ignores a switch request until 13 s (10 s min green + 3 s yellow) have passed and keeps the current phase. The agent sees the `can_switch` feature, so it can learn that all actions are equivalent when it is 0. An explicit mask is on my improvement list.</div></div>

<div class="qa" markdown="1"><p class="q">Why is the done flag always 0 in training?</p><div class="a" markdown="1">The episode ends because of the 1800-second time limit, not because the task ends. Traffic would continue, so the last state still has future cost. Setting done = 1 would tell the agent that the future is free at the end of each episode, a wrong target. This is the standard "truncation is not termination" rule.</div></div>

<div class="qa" markdown="1"><p class="q">How is the model checkpointed?</p><div class="a" markdown="1">When (ep + 1) % 20 == 0, `train_idqn` calls the `save` callback from `main.py`, which writes `models/idqn.pt` (each agent's online weights) and `results/train_idqn.csv`; a final save follows the loop. It is the latest model, not the best, and target nets, optimiser and buffers are not saved: fine for evaluation, not for exact resumption.</div></div>

<div class="qa" markdown="1"><p class="q">IDQN was trained with 14 features but evaluation runs with 18. How does that work?</p><div class="a" markdown="1">`load_controller("IDQN", env)` builds `IDQN(ids, 14, 4)`, loads `idqn.pt` and wraps it in `LocalView`, which cuts every observation to its first 14 entries. The 4 neighbour features are appended at the end by `_augment`, so the first 14 are exactly the training features in the same order. The XAI's `policy_fn` does the same slicing. `LocalView.act` uses the default `greedy=True`, so evaluation applies no epsilon; traffic uses seeds 1000-1002, unlike training seeds 0-99.</div></div>

<div class="qa" markdown="1"><p class="q">How are the Q-values used by XAI and the website?</p><div class="a" markdown="1">`policy_fn` calls `IDQN.q_values`, so SHAP explains the chosen action's Q-value, the surrogate tree imitates the argmax and counterfactuals find the smallest change that flips it. The backend stores the 4 values as `scores` per decision and the simulator shows them as "Q-value per phase".</div></div>

<div class="qa" markdown="1"><p class="q">The Q-values on the website are all negative. Is that a bug?</p><div class="a" markdown="1">No. The reward is minus a weighted sum of queues and waiting time, so it is never positive, and the discounted sum of negative rewards is negative. A value closer to zero means less expected future congestion. Only the differences between the 4 phases matter for the decision.</div></div>

<div class="qa" markdown="1"><p class="q">Why was IDQN trained for only 100 episodes when MAPPO got 300? Isn't that unfair?</p><div class="a" markdown="1">It was a wall-clock limit. A DQN episode took about 18 s against about 10 s for PPO, with three trainings in parallel, because IDQN does about 1,440 replay updates per episode while MAPPO does about 48. We say openly that the budgets differ, and we compare at equal budget using `wait_at_ep100`, the mean waiting time over episodes 90-99, which both methods reached: IDQN 37.2 s, MAPPO 38.5 s.</div></div>

<div class="qa" markdown="1"><p class="q">Isn't IDQN more sample-efficient? Why is it slower then?</p><div class="a" markdown="1">Sample efficiency counts environment steps, wall-clock counts compute. In theory IDQN learns more per SUMO step because it reuses data (in our runs the two were level at episode 100: 37.2 s against 38.5 s), but each step costs 4 updates (one per agent) with three forward passes each. MAPPO discards data but updates in a few large batches.</div></div>

<div class="qa" markdown="1"><p class="q">Why not prioritised experience replay?</p><div class="a" markdown="1">It needs a sum-tree, importance-sampling weights and two extra hyperparameters. In our multi-agent setting the transitions with the largest TD error are often old ones, made inconsistent by the neighbours' new behaviour, so PER could focus on stale data. For a first technique, uniform replay is simpler and easier to defend.</div></div>

<div class="qa" markdown="1"><p class="q">Why not a dueling network?</p><div class="a" markdown="1">We kept a plain head for simplicity, but dueling would fit this problem well: when `can_switch` is 0, all four actions have the same value, so a separate value stream V(s) plus small advantages A(s, a) is a natural representation. It is my first architectural improvement.</div></div>

<div class="qa" markdown="1"><p class="q">Why not one shared network for all four junctions?</p><div class="a" markdown="1">Parameter sharing with an agent id would give each network four times the data and is likely better. We kept separate networks so IDQN is the pure "fully independent" technique, which makes the contrast with MAPPO (shared actor, centralised critic) clear. Sharing is a sensible next step.</div></div>

<div class="qa" markdown="1"><p class="q">What would you improve first?</p><div class="a" markdown="1">(1) Train IDQN for 300 episodes to remove the budget asymmetry. (2) Add an action mask using `can_switch`. (3) Try a smaller buffer or fingerprints to reduce stale data. (4) Dueling head and parameter sharing. (5) Save the best checkpoint according to a validation run, not just the latest one. (6) n-step returns. For better cooperation: neighbour features, a cooperative reward, or value decomposition (VDN, QMIX).</div></div>

<div class="pagebreak"></div>

## Cheat sheet

<div class="grid2" markdown="1">
<div markdown="1">

**Files**
- `agents/dqn.py`: DQNConfig 22-33, mlp 36-37, ReplayBuffer 40-61, DQNAgent 64-103, IDQN 106-131, train_idqn 134-159
- `main.py` 37-40: `TrafficEnv(scenario="mixed", comm=False)`
- `evaluation/evaluate.py` 32-53: LocalView, load_controller
- `xai/explain.py` 42-50: policy_fn calls q_values

**Formulas**
```
Bellman: Q*(s,a)=E[r+g*max Q*(s',a')]
DDQN:    a*=argmax Q_online(s')
         y = r + g*(1-d)*Q_target(s',a*)
Huber:   d^2/2 if |d|<=1 else |d|-1/2
Soft:    th- <- 0.01*th + 0.99*th-
eps(t):  1 - 0.95*min(t/18000, 1)
Horizon: 1/(1-0.95)=20 steps=100 s
Reward:  -(queued + wait/100)/10
```

**Network:** 14 -> 128 ReLU -> 128 ReLU -> 4 (about 19k params), one online + one target per junction.

</div>
<div markdown="1">

**Numbers from the code**
- gamma 0.95, lr 5e-4 (Adam), batch 64
- buffer 50,000, warm-up 500, tau 0.01
- eps 1.0 to 0.05 over 18,000 steps (about 50 eps)
- grad clip 10, done flag always 0 (truncation)
- decision 5 s, yellow 3 s, min green 10 s, switch allowed after 13 s
- checkpoint every 20 episodes + at the end -> `models/idqn.pt`, `results/train_idqn.csv`

**Honest facts**
- IDQN 100 episodes, MAPPO 300
- about 18 s per DQN episode vs 10 s per PPO episode (3 runs in parallel)
- fair comparison: `wait_at_ep100` (eps 90-99) in `convergence.csv`
- no action mask: SUMO-RL ignores early switches; `can_switch` feature
- 100 eps = about 36k transitions < 50k buffer: nothing overwritten

**IDQN vs MAPPO in one line each**
- value vs policy; off vs on-policy; replay vs fresh data
- epsilon-greedy vs stochastic policy + entropy
- 4 separate nets vs shared actor + central critic
- local reward vs cooperative reward + neighbour queues

</div>
</div>
