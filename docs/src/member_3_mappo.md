<div class="cover">
<div class="kicker">Study guide, Member 3</div>
<h1>RL Technique 2: Multi-Agent PPO (MAPPO)</h1>
<p class="sub">Shared actor, centralised critic, GAE and the clipped objective: how our four traffic lights learn one cooperative policy, and how to defend it in the discussion.</p>
<div class="meta">Mohamed Ibrahim Omar</div>
</div>

<div class="pagebreak"></div>

## Your part in one paragraph

You own the second reinforcement-learning algorithm of the project, Multi-Agent Proximal Policy Optimisation (MAPPO), in `code/traffic_rl/agents/ppo.py`. MAPPO is a policy-gradient, on-policy, actor-critic method. One actor network is shared by all four traffic lights; it receives the light's own observation plus a one-hot agent id and outputs a probability for each of the four green phases. One critic network sees the global state (all four observations concatenated) and is used only during training to compute advantages. This pattern is called centralised training with decentralised execution (CTDE). The actor is trained with PPO's clipped surrogate objective, advantages come from Generalised Advantage Estimation (GAE), and an entropy bonus keeps the policy exploring. You trained two versions: MAPPO with neighbour communication and the cooperative reward, and the ablation MAPPO-noComm, which has neither. You also own how MAPPO is loaded deterministically for evaluation and how its probabilities are exposed to the XAI module and the website.

<div class="box key" markdown="1">
**What you must be able to do in the discussion**

- Derive the policy-gradient idea from REINFORCE and explain why a baseline and the advantage reduce variance.
- Write the PPO clipped objective and explain, with the two signs of the advantage, why clipping stabilises training.
- Write the GAE formula and say what lambda = 0 and lambda = 1 mean.
- Explain the entropy bonus and read the `H=` column in the training log.
- Give every hyperparameter in `PPOConfig` and say why it has that value.
- Explain parameter sharing with the agent one-hot, and CTDE with the centralised critic, using `_actor_in` and `_critic_in`.
- Explain the cooperative reward `r_i + 0.5 * mean(neighbour r)` and what the MAPPO-noComm ablation isolates (and what it does not).
- Compare MAPPO with IDQN: on-policy vs off-policy, sample efficiency, stability, credit assignment, stochastic vs deterministic policy.
- State the honest caveats: unequal training budgets, the equal-budget point `wait_at_ep100`, and why we compare on waiting time and not on training reward.
- Show where `act(greedy=True)` and `action_probs` are used by evaluation, XAI and the website.
</div>

{{file:docs/src/_system_overview.md}}

## Theory from first principles

### 1. What a policy-gradient method learns

IDQN (Member 2) learns a value for every action and then picks the best one. A policy-gradient method learns the policy directly: a network with parameters theta that outputs a probability distribution over actions, `pi_theta(a | o)`. Our goal is to maximise the expected discounted return:

```
J(theta) = E_{trajectories ~ pi_theta} [ sum_t gamma^t * r_t ]
```

We cannot differentiate through the simulator, but the policy-gradient theorem needs only the log-probability of the actions we took:

```
grad J(theta) = E [ sum_t grad log pi_theta(a_t | o_t) * G_t ]
G_t = r_t + gamma * r_{t+1} + gamma^2 * r_{t+2} + ...      (return from time t)
```

In words: make actions that were followed by a high return more likely, and actions followed by a low return less likely. This is **REINFORCE**. It is unbiased, but G_t sums hundreds of noisy rewards, so the gradient has very high variance.

### 2. Baseline, critic and the advantage

We can subtract any baseline b(o_t) that does not depend on the action without changing the expected gradient. The best simple choice is the state value V(o_t), the return we expect on average from this state. What is left is the **advantage**:

```
A(o_t, a_t) = Q(o_t, a_t) - V(o_t)
            = "how much better was this action than what we usually get here"
grad J = E [ grad log pi(a_t | o_t) * A_t ]
```

A positive advantage pushes the action's probability up, a negative one pushes it down. The value V is learned by a second network, the **critic**, so the method is called **actor-critic**. The simplest advantage estimate is the one-step temporal-difference (TD) error:

```
delta_t = r_t + gamma * V(s_{t+1}) - V(s_t)
```

### 3. GAE: Generalised Advantage Estimation (lambda = 0.95)

The one-step TD error has low variance but is biased when the critic is wrong. The full Monte-Carlo return is unbiased but has high variance. GAE mixes all n-step estimates with exponentially decaying weights:

```
A_t^GAE = delta_t + (gamma*lambda) * delta_{t+1} + (gamma*lambda)^2 * delta_{t+2} + ...
computed backwards:   gae_t = delta_t + gamma * lambda * gae_{t+1}
```

- **lambda = 0:** A_t = delta_t, the one-step TD error. Lowest variance, most bias from the critic.
- **lambda = 1:** A_t = G_t - V(s_t), the Monte-Carlo advantage. No bias from bootstrapping, highest variance.
- **lambda = 0.95 (ours):** close to Monte-Carlo, so a bad early critic does not mislead the actor too much, but the long tail of noisy future rewards is damped. With gamma = 0.95 as well, the effective horizon of the advantage is about 1 / (1 - 0.95 * 0.95), roughly 10 decisions, which is about 50 s of traffic. That is the right time scale for a queue to build up and drain.

The critic's training target is the return `R_t = A_t^GAE + V(s_t)`.

### 4. PPO: the clipped surrogate objective (clip = 0.2)

Plain actor-critic takes one gradient step per batch, because afterwards the data comes from an old policy. Several or large steps can make the policy collapse, and a bad policy then collects bad data, so it may never recover. PPO lets us reuse the same batch for several epochs safely. It uses the probability ratio between the new and the old policy:

```
ratio_t(theta) = pi_theta(a_t | o_t) / pi_old(a_t | o_t)
L_clip = E [ min( ratio_t * A_t ,  clip(ratio_t, 1 - 0.2, 1 + 0.2) * A_t ) ]
```

**Why clipping stabilises training.** Look at the two signs of the advantage:

- **A > 0 (good action):** we want to raise its probability. Once the ratio exceeds 1.2, the clipped term is constant, the minimum picks it, and the gradient becomes zero. The policy cannot get more than 20 % greedier on this sample in one update.
- **A < 0 (bad action):** we want to lower its probability. Once the ratio drops below 0.8, the gradient again becomes zero.
- The `min` makes the objective a **pessimistic lower bound**: clipping only removes the incentive to move further in the direction that already looks good; it never hides a change that makes things worse.

So PPO approximates a trust region (as in TRPO) with only first-order gradients. Each update stays close to the policy that collected the data, which is exactly the condition under which the advantage estimates are still valid.

### 5. The full loss, value loss and entropy bonus

```
loss = -L_clip  +  0.5 * (V(s) - R)^2  -  0.01 * H(pi(. | o))
H(pi) = - sum_a pi(a|o) * log pi(a|o)       (entropy, in nats)
```

- The **value loss** is a plain mean-squared error between the critic and the GAE return, weighted by `vf_coef = 0.5`. Our code does not clip the value loss.
- The **entropy bonus** rewards uncertainty in the policy. Without it the actor can become deterministic too early and stop exploring other phases. With 4 actions, the maximum entropy is ln 4, about 1.39 nats (a uniform policy); 0 means the policy always picks the same phase.
- **H in the training log** is the mean entropy over all minibatch steps of that episode's update. A slow fall means growing confidence; a crash to near 0 early means premature convergence; H stuck near ln 4 means nothing is being learned.

### 6. From PPO to MAPPO

MAPPO (Yu et al. 2022) is PPO applied to several cooperating agents, with two ingredients.

**Parameter sharing.** One actor network serves all four lights. Each light feeds its own observation plus a one-hot id (`[1,0,0,0]` for J1 and so on). Every decision of every light trains the same network, so each update sees four times the data of a single independent learner. The junctions share the same lane layout and phases, so what one light learns transfers to the others. The one-hot id still lets the network specialise where it must, for example at J1, next to the incident road.

**Centralised training, decentralised execution (CTDE).** The actor only uses local information, so at execution time each light decides on its own, with no central computer. The critic is only needed to compute advantages during training, so it is allowed to "cheat" and look at the global state. This helps with two multi-agent problems:

- **Non-stationarity.** From one agent's point of view, the other three agents are part of the environment, and they keep changing as they learn. A value function that sees only local data is chasing a moving target. A critic that sees all four observations can explain much of what the others do, so its value targets are more stable.
- **Credit assignment.** A light's queue can grow because of its own choice or because its neighbour just released a platoon. A critic that sees the neighbour's state can attribute the change to the right cause, so the advantage of a local action is less noisy.

### 7. The cooperative reward

Each light's local reward is `r_i = -(queued vehicles + waiting seconds / 100) / 10` on its own incoming lanes. With communication on, the training reward becomes

```
r_i_coop = r_i + 0.5 * mean( r_j  for j in neighbours(i) )
```

In our grid every junction has exactly two neighbours. The term makes a light care about not flooding the next junction: holding a green that dumps cars into a jammed neighbour now costs reward. The weight 0.5 keeps the agent's own queue the main signal, so it does not sacrifice its own traffic for the neighbours.

## Code deep dive

### Configuration and network shape (`code/traffic_rl/agents/ppo.py`, lines 24-40)

```python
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
```

- `mlp` builds both networks: two hidden layers of 128 units with **Tanh**. Tanh is the usual choice in PPO implementations because its bounded outputs keep the logits and values smooth; IDQN uses ReLU.

### Building the model and its inputs (lines 46-63)

```python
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
```

- **Actor input size** is `obs_dim + n`: 18 + 4 = **22** with communication, 14 + 4 = **18** for MAPPO-noComm. Output: 4 logits, one per phase.
- **Critic input size** is `obs_dim * n + n`: 18 x 4 + 4 = **76** with communication, 14 x 4 + 4 = **60** without. Output: one value.
- **One** Adam optimiser covers both networks; they share no layers.
- `self.eye` is the 4 x 4 identity; row i is agent i's one-hot id.
- `_actor_in` stacks the four local observations into a 4-row batch and glues the id onto each row. One forward pass decides for all four lights at once.
- `_critic_in` concatenates the four observations into one global vector, repeats it four times and adds each agent's id. So the critic computes `V(global state, id_i)`: one value per agent, because each agent has its own reward stream. It is not a single team value.

### Acting and exposing probabilities (lines 69-81)

```python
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
```

- `act` uses only `_actor_in`, never the critic. That is decentralised execution in code.
- `greedy=True` is the **default**, so whoever calls `act(obs)` gets the argmax phase: a deterministic policy. Training never calls `act`; it samples in `train_mappo` instead (below).
- `action_probs` gives the softmax probabilities for one agent on a batch of observations. It adds that agent's one-hot to every row. This is the function the XAI module and the website call.

### GAE and returns (lines 91-110)

```python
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
```

- The buffer holds one whole episode. `x_a` and `x_c` are the actor and critic inputs of all T steps for all 4 agents, so `T x 4` samples. `old_logp` is the log-probability under the policy that collected the data, needed for the PPO ratio.
- Rewards are scaled by `reward_scale = 0.1` first.
- `last_v` is the critic's value of the state after the final step. The episode ends because of the time limit, not because the traffic problem is "solved", so we **bootstrap** from it instead of treating the end as a terminal state. There is no done mask, because a buffer never contains more than one episode.
- The loop runs backwards and is exactly the GAE recursion: `delta` is the TD error and `gae` accumulates it with weight `gamma * lam`. It is vectorised over the 4 agents.
- `ret = adv + values` is the critic target, built from the **unnormalised** advantages.
- **Advantage normalisation:** yes, the code does it, once over the whole episode batch (all agents and steps together): zero mean and unit standard deviation. This keeps the size of the policy step independent of the reward scale.

### The PPO update loop (lines 112-128)

```python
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
```

- 8 epochs over the same batch; each epoch shuffles the samples (`randperm`) and cuts them into minibatches of 256.
- `ratio = exp(logp - old_logp)` is the probability ratio, computed in log space for numerical stability.
- `s1` is the unclipped term, `s2` the clipped one, and `pg_loss` is the negative of their minimum, because the optimiser minimises.
- `v_loss` is the plain MSE to the GAE return; `ent` is the mean entropy.
- `loss` combines all three with `vf_coef = 0.5` and `ent_coef = 0.01`, exactly the formula in the theory section.
- The gradient norm is clipped to 0.5 before the Adam step: a second safety belt against a single huge update.
- The function returns the mean policy loss, value loss and entropy over all minibatch steps. That mean entropy is the `H` in the log.

### Collecting an episode (lines 131-149)

```python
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
```

- `obs_dim` comes from the environment, so the same code builds the 22-input actor (comm) or the 18-input actor (noComm).
- `env.reset(seed=ep)`: the seed also picks the random scenario of the `mixed` curriculum, so the episode sequence is reproducible.
- During training the action is **sampled** from the Categorical distribution. This is how PPO explores; there is no epsilon.
- One update per episode: 1800 s / 5 s is about 360 decisions x 4 agents, about 1440 samples, so about 6 minibatches per epoch and about 48 gradient steps.
- After the update (lines 150-157) the episode metrics are logged with the format `[MAPPO] ep ... R=... wait=...s H=...`, and every 20 episodes a checkpoint saves `models/mappo.pt` and `results/train_mappo.csv`.

### The cooperative reward (`code/traffic_rl/env/traffic_env.py`, lines 204-206)

```python
        self.reward_sum += sum(rew.values())  # local reward only, so episode reward is comparable across methods
        if self.coop > 0:
            rew = {a: rew[a] + self.coop * float(np.mean([rew[n] for n in self.neighbours(a)])) for a in self.agent_ids}
```

- `main.py` builds the MAPPO environment with `comm=True, coop_reward=0.5`, and the noComm one with `comm=False, coop_reward=0.0`.
- The reward MAPPO **learns from** is the mixed one, and in our training runs the reward printed as `R=` (column `cumulative_reward` of `train_mappo.csv`) also includes the cooperative term: at similar waiting times it is about 1.5 times the noComm and IDQN training reward, which matches the 0.5 term. The training-curve plot says so on its axis ("MAPPO includes its 0.5x neighbour term"). So it is not comparable with the noComm or IDQN training reward.
- Detail in case you are asked: `traffic_env.py` changed after the training runs started. In the current file, line 204 accumulates `reward_sum` **before** the mixing, so future runs log the local reward only. Evaluation has no cooperative term at all. Either way: **compare methods on waiting time, not on training reward.**

### Evaluation loading (`code/traffic_rl/evaluation/evaluate.py`, lines 32-42 and 54-59)

```python
class LocalView:
    """Feeds only the local part of the observation to a controller trained without communication."""

    def __init__(self, ctrl):
        self.ctrl, self.name = ctrl, ctrl.name

    def reset(self):
        self.ctrl.reset()

    def act(self, obs):
        return self.ctrl.act({a: o[:N_LOCAL] for a, o in obs.items()})
...
    if name == "MAPPO-noComm":
        c = MAPPO(ids, N_LOCAL, A).load(MODELS / "mappo_nocomm.pt")
        c.name = name
        return LocalView(c)
    if name == "MAPPO":
        return MAPPO(ids, env.obs_dim, A).load(MODELS / "mappo.pt")
```

- Evaluation uses one environment with `comm=True` and no cooperative reward, so all five methods are scored with the same local reward.
- MAPPO-noComm is rebuilt with `N_LOCAL = 14` inputs and wrapped in `LocalView`, which cuts the 4 neighbour features off.
- `run_episode` calls `ctrl.act(obs)` with no argument, so `greedy=True`: evaluation uses the **deterministic argmax policy**, which makes results reproducible for a given seed.

### Where `action_probs` goes

- `xai/explain.py`, `policy_fn` (line 42) returns `action_probs` for MAPPO and `q_values` for IDQN. It also cuts the input to 14 features for a `LocalView` controller.
- `policy_fn` is used by the SHAP explainer (`ShapExplainer.explain`), by counterfactuals (`counterfactual`) and by the natural-language explanation (`explain_decision`). The decision-tree surrogate is trained on logged actions instead.
- `server/api.py` (line 111) stores `policy_fn(ctrl, a)(obs)` as `scores` for every decision. The simulator page of the website shows them under the heading "Policy probability per phase" for MAPPO and "Q-value per phase" for IDQN.

## Hyperparameters

| Parameter | Value | Meaning | Why this value |
|---|---|---|---|
| `gamma` | 0.95 | discount factor | horizon of about 20 decisions (100 s); traffic consequences are short-term. Same as IDQN, for a fair comparison |
| `lam` | 0.95 | GAE lambda | standard value; low variance without trusting an early critic too much |
| `lr` | 3e-4 | Adam learning rate for actor and critic | the standard PPO learning rate; stable with 8 epochs of reuse |
| `clip` | 0.2 | PPO clip range | the value from the PPO paper; policy ratio stays in [0.8, 1.2] |
| `epochs` | 8 | passes over each episode's batch | more reuse of expensive SUMO data; clipping makes it safe |
| `minibatch` | 256 | samples per gradient step | about 6 minibatches per episode of about 1440 samples |
| `ent_coef` | 0.01 | entropy bonus weight | keeps exploring without drowning the policy gradient |
| `vf_coef` | 0.5 | value loss weight | standard; balances critic and actor in the shared optimiser |
| `max_grad_norm` | 0.5 | gradient norm clip | prevents a single exploding update |
| `reward_scale` | 0.1 | multiplies rewards before GAE | raw episode rewards are large and negative; scaling keeps value targets around O(10) (code comment) so the critic's MSE does not dominate the loss |
| `hidden` | 128 | width of the 2 hidden layers | input is at most 76 numbers; 128 is enough capacity and trains fast on CPU |

## Design decisions and rejected alternatives

**Independent PPO (IPPO), one PPO per light with a local critic.** Simpler, but a local critic suffers from the other learners' non-stationarity and cannot see why a neighbour's platoon arrived. We already have an independent learner (IDQN), so a centralised critic gives a real contrast.

**QMIX.** A value-based method that learns per-agent Q-values and mixes them into a team Q with a monotonic mixing network. It needs a team reward, a mixing hypernetwork, a joint replay buffer and target networks, and it would make both our algorithms value-based. MAPPO gives a policy-gradient method to compare with DQN, a better contrast for the rubric.

**Separate actors per light (no parameter sharing).** Four networks would each see only a quarter of the data, so they would likely learn slower from the same simulation time, and SUMO time is our bottleneck. The junctions are almost identical, so sharing is natural; the one-hot id gives back the ability to specialise.

**Attention-based communication (for example learned messages between agents).** More expressive, but harder to train and to explain, and overkill for a 2 x 2 grid with two neighbours per junction. Our messages are four readable neighbour queues, which SHAP and counterfactuals can explain directly.

## Connections to neighbouring members

- **Member 1 (environment):** gives you `obs_dim`, the 4 actions and the local reward. The reward scale of the environment is why `reward_scale = 0.1` exists. The minimum green and yellow times are enforced by SUMO-RL, not by your actor, so a switch the actor asks for too early is ignored and the light keeps its green until the actor asks again at a later decision.
- **Member 4 (communication and cooperative reward):** owns the 4 `nbr_queue_*` features (built in `_augment`) and the 0.5 cooperative weight. You consume both. The MAPPO vs MAPPO-noComm ablation is their rubric row "both agents and their interaction", and your part of the defence is that the critic and the learning rule are identical in both runs.
- **Member 2 (IDQN):** same `gamma`, `hidden`, environment and evaluation; you defend "comparison of the two techniques" together.
- **Member 5 (evaluation):** loads your model through `load_controller`, runs it greedily and computes `convergence.csv`, including `wait_at_ep100`.
- **Member 6 (XAI):** calls your `action_probs` through `policy_fn` for SHAP, counterfactuals and explanations.

## Results

<div class="box warn" markdown="1">
**Honest facts to state openly**

- MAPPO and MAPPO-noComm were trained for **300 episodes** each, IDQN for **100**. The budgets are unequal, which in principle favours the method trained longer (yet IDQN, with 100 episodes, is best overall in evaluation). The column `wait_at_ep100` in `results/convergence.csv` (mean waiting time over training episodes 90-99) compares all methods at the same budget, and we report it next to the final numbers: IDQN 37.2 s, MAPPO 38.5 s, MAPPO-noComm 83.9 s.
- One PPO episode takes about **10 s** of wall-clock time on our machine, against about **18 s** for DQN (total training time divided by episodes: 52 min / 300 and 30 min / 100, with the trainings sharing the CPU). PPO does one batched update per episode; DQN does a gradient step at every decision for every agent.
- The training reward printed for MAPPO includes the cooperative term, so it is not comparable with MAPPO-noComm's or IDQN's. Also, all methods explore differently during training, and the scenario mix changes per episode. In evaluation, the episode reward is local only for every method.
</div>

Read the waiting-time tables first (mean and standard deviation over 3 seeds per scenario), then `convergence.csv`, where `wait_at_ep100` is the equal-budget comparison with IDQN. Never compare methods on the training reward column.

{{file:code/results/results_snapshot.md}}

## Discussion questions with model answers

<div class="qa" markdown="1"><p class="q">What is MAPPO in one sentence?</p><div class="a" markdown="1">It is PPO for several cooperating agents, with one shared actor that acts on local observations and a centralised critic that sees the global state during training only.</div></div>

<div class="qa" markdown="1"><p class="q">Why is MAPPO called on-policy, and what does that cost us?</p><div class="a" markdown="1">The gradient is only valid for data collected by the current policy, so after each update the old episode is thrown away. We reuse it for 8 epochs thanks to clipping, but we cannot keep a replay buffer like DQN. The cost is sample efficiency; the benefit, in theory, is a direct, stable optimisation of the policy. In our run MAPPO's training curve still had large spikes between about episodes 130 and 240, and by our criterion it converged only at episode 299 of 300.</div></div>

<div class="qa" markdown="1"><p class="q">Write the REINFORCE gradient and explain its weakness.</p><div class="a" markdown="1">`grad J = E[ grad log pi(a_t|o_t) * G_t ]`. It is unbiased, but G_t sums hundreds of noisy rewards, so the variance is huge and learning is slow. Subtracting a baseline V(o_t) gives the advantage and reduces the variance without adding bias.</div></div>

<div class="qa" markdown="1"><p class="q">What is the advantage and why do we use it instead of the return?</p><div class="a" markdown="1">`A = Q(s,a) - V(s)`: how much better this action was than the average action in this state. Its sign tells the actor directly whether to make the action more or less likely, and it has much lower variance than the raw return.</div></div>

<div class="qa" markdown="1"><p class="q">Explain the clipped objective for a positive and a negative advantage.</p><div class="a" markdown="1">For A > 0, once the ratio pi_new/pi_old exceeds 1.2 the clipped term is flat, so there is no gradient pushing further. For A < 0, the same happens below 0.8. The min makes it a pessimistic bound, so the policy never gets rewarded for moving far from the policy that collected the data.</div></div>

<div class="qa" markdown="1"><p class="q">Write GAE and explain lambda.</p><div class="a" markdown="1">`delta_t = r_t + gamma * V(s_{t+1}) - V(s_t)` and `A_t = sum_k (gamma * lambda)^k * delta_{t+k}`, computed backwards as `gae = delta + gamma * lambda * gae`. Lambda = 0 gives the one-step TD error (low variance, biased by the critic), lambda = 1 gives the Monte-Carlo advantage (unbiased, high variance). We use 0.95, close to Monte-Carlo but damped.</div></div>

<div class="qa" markdown="1"><p class="q">Why do you bootstrap from last_v at the end of the episode?</p><div class="a" markdown="1">The episode ends because of the time limit, not because a terminal state was reached. Traffic keeps flowing after 1800 s, so treating the end as zero future reward would be wrong. We use the critic's value of the final state instead (lines 97-98 and 104).</div></div>

<div class="qa" markdown="1"><p class="q">What does the H column in the training log show?</p><div class="a" markdown="1">The mean entropy of the policy over all minibatch steps of that episode's update, in nats. With 4 phases the maximum is ln 4, about 1.39, for a uniform policy. It should fall slowly as the policy becomes confident. A collapse to near 0 early would mean premature convergence, and that is what the 0.01 entropy bonus prevents.</div></div>

<div class="qa" markdown="1"><p class="q">Does your code normalise advantages and clip the value loss?</p><div class="a" markdown="1">It normalises advantages once per update over the whole episode batch to zero mean and unit standard deviation (line 110). The value loss is a plain MSE to the GAE return, weighted by 0.5, without value clipping (line 120). Returns are built from the unnormalised advantages (line 108).</div></div>

<div class="qa" markdown="1"><p class="q">Why reward_scale = 0.1?</p><div class="a" markdown="1">Over an episode the summed negative rewards are large. Multiplying by 0.1 keeps the critic's targets around order 10, so the value MSE does not dominate the shared loss and the gradient clipping at 0.5 does not cut every step. Advantages are normalised anyway, so the scale only matters for the critic.</div></div>

<div class="qa" markdown="1"><p class="q">How big are your networks?</p><div class="a" markdown="1">Both are MLPs with two hidden layers of 128 Tanh units. The actor has 22 inputs with communication (18 features + 4 id) and 4 outputs. The critic has 76 inputs (4 x 18 + 4) and 1 output. Without communication the inputs are 18 and 60.</div></div>

<div class="qa" markdown="1"><p class="q">Why one shared actor instead of four?</p><div class="a" markdown="1">Every decision of every light trains the same network, so each update has four times the data, and SUMO time is our bottleneck. The junctions are almost identical, so the knowledge transfers. The one-hot id lets the network still behave differently per junction when the situation requires it.</div></div>

<div class="qa" markdown="1"><p class="q">What is CTDE and where is it in your code?</p><div class="a" markdown="1">Centralised training, decentralised execution. `_critic_in` concatenates all four observations, but the critic is only called in `train_mappo` and `update`. `act` only calls the actor on `_actor_in`, which holds the agent's own observation and id. At deployment each light needs only its own sensors (plus neighbour queues when comm is on).</div></div>

<div class="qa" markdown="1"><p class="q">How does the centralised critic help with non-stationarity?</p><div class="a" markdown="1">For each agent, the other three are part of the environment and keep changing as they learn. A critic that sees only local data is chasing a moving target. Our critic sees the other agents' states, so it can explain part of their effect and its value targets change less.</div></div>

<div class="qa" markdown="1"><p class="q">How does it help with multi-agent credit assignment?</p><div class="a" markdown="1">A light's queue can grow because of its own action or because a neighbour released cars. The critic sees the neighbour's state, so its baseline already accounts for that, and the advantage of the local action is less noisy. It is still a per-agent value V(s, id_i) trained on each agent's own reward, not a counterfactual credit method like COMA.</div></div>

<div class="qa" markdown="1"><p class="q">Explain the cooperative reward.</p><div class="a" markdown="1">`r_i + 0.5 * mean(r_j)` over the two neighbours' local rewards. A light is now also punished if its neighbours' queues grow, so it learns not to flood them. The weight 0.5 keeps its own junction the main concern. It is set in `main.py` and applied in `traffic_env.py` line 206.</div></div>

<div class="qa" markdown="1"><p class="q">What does the MAPPO-noComm ablation isolate, and what are its limits?</p><div class="a" markdown="1">It keeps the same algorithm, shared actor, centralised critic and hyperparameters, and removes both the 4 neighbour-queue features and the cooperative reward. So the difference to MAPPO is the effect of this interaction package. Because both are removed together, it cannot tell which one of the two caused the difference; that would need two more runs. In our results the two are within about 1 s in off_peak, peak and incident; in surge MAPPO gridlocked on one seed and noComm on two (87 s against 225 s mean wait), which with 3 seeds and huge standard deviations is a hint, not a significant result.</div></div>

<div class="qa" markdown="1"><p class="q">How is MAPPO run in evaluation?</p><div class="a" markdown="1">`load_controller` builds MAPPO with `env.obs_dim` and loads `models/mappo.pt`. For noComm it builds it with 14 inputs and wraps it in `LocalView`, which cuts the neighbour features. `run_episode` calls `act(obs)` with the default `greedy=True`, so each light takes the argmax phase: deterministic and reproducible.</div></div>

<div class="qa" markdown="1"><p class="q">Why train stochastically but evaluate deterministically?</p><div class="a" markdown="1">Sampling is how PPO explores, and the gradient formula needs the sampled action's probability. In evaluation we want the policy's best guess, reproducible results per seed, and a fair comparison with IDQN, which is also greedy in evaluation. A real traffic light should not act randomly.</div></div>

<div class="qa" markdown="1"><p class="q">How do XAI and the website use your model?</p><div class="a" markdown="1">`action_probs` returns the softmax over the 4 phases for one agent. `policy_fn` in `explain.py` wraps it for SHAP, counterfactuals and natural-language explanations, and `api.py` stores it as `scores` for every decision. The simulator page shows them as "Policy probability per phase".</div></div>

<div class="qa" markdown="1"><p class="q">Compare MAPPO and IDQN conceptually.</p><div class="a" markdown="1">IDQN is value-based and off-policy: it learns Q-values, explores with epsilon-greedy and reuses old data from a replay buffer, so in theory it is more sample-efficient (in our runs the two were level at episode 100: IDQN 37.2 s, MAPPO 38.5 s) but can be unstable because of bootstrapping and non-stationary replay data. MAPPO is policy-based and on-policy: it learns probabilities directly, explores by sampling, and uses clipping for stable updates, but needs fresh data (in our run its training curve was the spikier one, with large spikes between about episodes 130 and 240). IDQN has no shared information between lights; MAPPO shares the actor and has a centralised critic, which is meant to address credit assignment. IDQN's policy is the argmax of Q; MAPPO's is a distribution, which we argmax in evaluation. In our evaluation IDQN was best overall (35.8 s, 21.8% less waiting than Fixed-time) and never gridlocked; MAPPO was as good or slightly better in off_peak, peak and incident but gridlocked on surge seed 1001, so its overall mean is about the same as Fixed-time (45.6 s against 45.8 s).</div></div>

<div class="qa" markdown="1"><p class="q">The two methods had different training budgets. Is the comparison fair?</p><div class="a" markdown="1">Not by final numbers alone. MAPPO and noComm had 300 episodes and IDQN 100. That is why `convergence.csv` has `wait_at_ep100`, the mean waiting time over training episodes 90-99, which compares all three at the same budget: IDQN 37.2 s, MAPPO 38.5 s, MAPPO-noComm 83.9 s. We report both and say so openly.</div></div>

<div class="qa" markdown="1"><p class="q">Why not compare methods by training reward?</p><div class="a" markdown="1">MAPPO optimises a different reward (with the cooperative term) and its logged training reward includes that term, the methods explore differently during training, and each episode has a random scenario. Waiting time is measured identically by SUMO for every method, so it is the fair metric. In evaluation the reward is local only for all methods.</div></div>

<div class="qa" markdown="1"><p class="q">PPO episodes take about 10 s and DQN episodes about 18 s. Why?</p><div class="a" markdown="1">IDQN does a gradient step for each of the 4 agents at every decision, so about 360 x 4 small updates per episode. MAPPO only does forward passes during the episode, then one batched update of about 48 minibatch steps at the end. Simulation time is the same; the learning overhead differs.</div></div>

<div class="qa" markdown="1"><p class="q">Can the actor request an unsafe switch?</p><div class="a" markdown="1">No. The actor only chooses the next green phase. SUMO-RL inserts the 3 s yellow and enforces the 10 s minimum green: a switch requested too early is ignored, the light keeps its green, and the actor must ask again at the next decision 5 s later. Safety is guaranteed by the environment, not learned.</div></div>

<div class="pagebreak"></div>

## Cheat sheet

<div class="grid2" markdown="1">
<div markdown="1">

**Formulas**

```
ratio  = pi_new(a|o) / pi_old(a|o)
L_clip = E[min(ratio*A, clip(ratio,0.8,1.2)*A)]
delta  = r + gamma*V(s') - V(s)
gae    = delta + gamma*lambda*gae   (backwards)
R      = A + V                      (critic target)
loss   = -L_clip + 0.5*(V-R)^2 - 0.01*H
H      = -sum pi log pi   (max ln 4 = 1.39)
coop   = r_i + 0.5*mean(r_neighbours)
```

**Config (`PPOConfig`)**
gamma 0.95, lambda 0.95, lr 3e-4, clip 0.2, 8 epochs, minibatch 256, ent 0.01, vf 0.5, grad norm 0.5, reward_scale 0.1, hidden 128, Tanh.

**Sizes**
actor 22 -> 128 -> 128 -> 4 (noComm 18)
critic 76 -> 128 -> 128 -> 1 (noComm 60)

</div>
<div markdown="1">

**Key lines in `ppo.py`**

- 51-52 actor and critic built
- 57-63 `_actor_in`, `_critic_in` (CTDE)
- 69-73 `act`, greedy argmax by default
- 75-81 `action_probs` for XAI and web
- 96 reward_scale; 103-107 GAE
- 110 advantage normalisation
- 117-122 ratio, clip, value, entropy, loss
- 125 gradient clipping
- 142 sampling during training

**Say these out loud**

- Shared actor = 4x data, one-hot = specialisation.
- Critic sees all, only in training; actor sees local.
- Clipping = trust region = safe 8 epochs.
- noComm removes features **and** coop reward together.
- Budgets 300 vs 100: use `wait_at_ep100`.
- About 10 s per PPO episode vs about 18 s DQN.
- Compare on waiting time, not training reward.

</div>
</div>
