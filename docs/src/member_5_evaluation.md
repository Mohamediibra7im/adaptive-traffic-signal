<div class="cover">
<div class="kicker">Study guide, Member 5</div>
<h1>Evaluation, Experiments and Integration</h1>
<p class="sub">How we test whether the learning traffic lights are better: KPIs, cumulative reward, convergence and execution time; the experimental protocol; the command line, the FastAPI backend, the static export and the Results page.</p>
<div class="meta">Maram Mahmoud Taha</div>
</div>

<div class="pagebreak"></div>

## Your part in one paragraph

You turn trained networks into evidence. Members 2 and 3 deliver `models/idqn.pt`, `models/mappo.pt` and `models/mappo_nocomm.pt`; Member 4 delivers the two baselines. Your `traffic_rl/evaluation/evaluate.py` runs all five controllers on the same four scenarios with the same three held-out seeds in one-hour SUMO episodes, and records traffic KPIs, cumulative reward and time per decision. `traffic_rl/evaluation/plots.py` turns training logs into learning curves and a convergence table, and evaluation rows into bar charts and a heat-map. You also own the glue: `main.py` (one command line for every step), `traffic_rl/server/api.py` (FastAPI backend that runs live SUMO episodes for the website), `traffic_rl/server/export.py` (static JSON so the website works offline) and the website's Results page. In the rubric you defend "two evaluation methods with results", "results analysis and interpretation" and "integration of all components".

<div class="box key" markdown="1">
**What you must be able to do in the discussion**

- Name our four evaluation methods and justify each in one sentence.
- Explain the protocol: 5 methods x 4 scenarios x 3 seeds (1000, 1001, 1002), 3600 s, greedy policies, mean ± sample std.
- Explain why training curves are compared on waiting time, and what `wait_at_ep100` is for.
- Compute a standard error and a rough 95% interval with n = 3, and say why 3 seeds is weak evidence.
- State the convergence criterion exactly.
- Explain what `ms_per_decision` measures and what it leaves out.
- Draw the API: six endpoints, which hold the lock, what JSON they return.
- Explain how the website chooses between live backend and static files.
- Read the three figures and tables aloud, including sign conventions.
- Name the honest limitations before being asked: unequal budgets, the surge gridlocks of MAPPO and MAPPO-noComm, 3 seeds, simulation only.
</div>

{{file:docs/src/_system_overview.md}}

## 1. Theory you need

### 1.1 Why each metric

All traffic KPIs come from SUMO's `tripinfo` output: one line per vehicle with departure, arrival, waiting time, duration and time loss.

| Metric | Column | Definition | Why |
|---|---|---|---|
| Waiting time | `avg_waiting_time` | mean seconds per vehicle below 0.1 m/s | main KPI: what drivers feel, what the reward penalises |
| Travel time | `avg_travel_time` | mean trip `duration` | catches a controller that cuts stops but lengthens trips |
| Time loss | `avg_time_loss` | time lost versus driving at desired speed | includes slowing, not only stops; stored in the CSV and API; in the overall table of `results_snapshot.md`, not in `eval_tables.md` |
| Throughput | `throughput` | vehicles that arrived | a jam finishes fewer trips |
| Queue | `avg_queue` | mean halted vehicles in the network per step | network-wide view |
| Switches per hour | `switches_per_hour` | phase changes per light per hour | stability; each switch costs 3 s of yellow |
| Cumulative reward | `cumulative_reward` | sum of the LOCAL reward of all four agents | the RL objective; in evaluation no cooperative term exists, so it is comparable |
| Execution time | `ms_per_decision` | ms of `ctrl.act()` per agent decision | real-time feasibility |
| Training time | `training_time_min` | wall-clock minutes of training | cost of obtaining the controller |

SUMO normally writes a tripinfo line only when a vehicle arrives. We add `--tripinfo-output.write-unfinished`, so vehicles still in the network at the end are counted too. Otherwise a controller that leaves cars stuck would look better, because its worst trips would be missing. This affects the wait, travel and time-loss means; throughput still counts only arrived vehicles. The broken-down `incident` car is removed from the list.

### 1.2 Mean, standard deviation, standard error, confidence intervals

Each (scenario, method) pair has n = 3 values, one per seed.

- **Mean:** m = (x1 + x2 + x3) / 3.
- **Sample standard deviation:** s = sqrt( sum of (xi minus m) squared / (n minus 1) ). We divide by n minus 1 because m was estimated from the same data. pandas `.std()` and our TypeScript `meanStd` both do this.
- **Standard error:** SE = s / sqrt(n). The std says how much single runs vary; the SE says how uncertain the mean is.
- **95% confidence interval:** m ± t x SE, with t from the Student t distribution with n minus 1 degrees of freedom. For n = 3, t is about 4.30, so the interval is roughly m ± 2.5 x s. Wide.

The code reports only mean and std; SE and intervals you compute by hand if asked. The rule to say: heavily overlapping error bars mean three seeds cannot separate the methods; a gap of several std that repeats in every scenario is believable. The overall tables show only means, because their spread would be mostly between scenarios, not between seeds.

### 1.3 Held-out seeds, several seeds, several scenarios

The seed fixes the random Poisson arrival times (and, in `surge`, which entries surge and when). Testing on traffic the agent trained on could reward memorisation, so we test on other seeds: generalisation to new traffic from the same distribution. Several seeds are needed because one episode is one random sample. Several scenarios are needed because a controller can shine in light traffic and fail under an incident; so we show per-scenario results first and the overall mean second.

<div class="box warn" markdown="1">
**Honest point: the seed numbers are disjoint from training.** Both trainers call `env.reset(seed=ep)` for `ep` in `range(episodes)`, so IDQN trained on seeds 0 to 99 and the MAPPO variants on 0 to 299. Evaluation uses 1000, 1001 and 1002 (`main.py evaluate` starts at 1000), the XAI run uses 2000 and the demo and web export use 3000, so no evaluation or explanation episode reuses a training seed.
</div>

### 1.4 Deterministic policies at test time

In training IDQN is epsilon-greedy and MAPPO samples from its softmax. At test time we measure the policy, not the exploration noise, so both act greedily (`act(obs, greedy=True)`, the default, takes the argmax). The baselines are deterministic anyway. The only randomness left is the traffic, fixed by the seed, so runs are reproducible.

### 1.5 What convergence means

In theory an algorithm has converged when its policy stops changing. With neural networks and noisy episodes we judge it on the learning curve. Our rule in `plots.py`: smooth the per-episode waiting time with a 10-episode moving average; the final level is the mean of the last 10 smoothed values; convergence is the first episode after which the smoothed curve stays within 10% of that level until the end.

We use waiting time, not reward, because it is the KPI we care about, because each training episode has a random scenario so the reward scale jumps, and because MAPPO optimises a different objective (it adds the cooperative term). Cautions: "converged after k episodes" means "stopped changing", not "good", so read it with `final_avg_wait`; and a longer-trained method settles more easily, hence `wait_at_ep100`.

### 1.6 Wall-clock time versus sample efficiency

**Sample efficiency** is how many episodes a method needs to reach a level; **wall-clock** is minutes on our machine. They differ because cost per episode differs: IDQN does a gradient step at every decision for four agents, MAPPO one batch of PPO epochs per episode. In traffic control the simulator is the expensive part, so sample efficiency matters most. Our wall-clock numbers are rough: `main.py` sets `torch.set_num_threads(2)` because trainings ran in parallel. **Execution time at deployment** is separate: one decision is due every 5 simulated seconds, so milliseconds are far inside real time.

## 2. Code deep dive

### 2.1 The five methods and the loader

`code/traffic_rl/evaluation/evaluate.py`, lines 45 to 60:

```python
def load_controller(name, env):
    """Build a controller for an env created with comm=True."""
    ids, A = env.agent_ids, env.n_actions
    if name == "Fixed-time":
        return FixedTime(env)
    if name == "Actuated":
        return Actuated(env)
    if name == "IDQN":
        return LocalView(IDQN(ids, N_LOCAL, A).load(MODELS / "idqn.pt"))
    if name == "MAPPO-noComm":
        c = MAPPO(ids, N_LOCAL, A).load(MODELS / "mappo_nocomm.pt")
        c.name = name
        return LocalView(c)
    if name == "MAPPO":
        return MAPPO(ids, env.obs_dim, A).load(MODELS / "mappo.pt")
    raise ValueError(name)
```

- `METHODS` (line 29) fixes the order of every table and figure.
- The environment is built with `comm=True` (18 features), so all five methods share one environment and one set of seeds.
- IDQN and MAPPO-noComm were trained on 14 local features, so `LocalView` (lines 32 to 42) passes `o[:N_LOCAL]`. This works because the 4 neighbour queues are appended at the end.
- An unknown name raises an error rather than evaluating the wrong thing.

### 2.2 One episode and the timing

`evaluate.py`, lines 63 to 79:

```python
def run_episode(env, ctrl, scenario, seed, log_decisions=False):
    obs = env.reset(scenario=scenario, seed=seed)
    ctrl.reset()
    done, t_act, decisions = False, 0.0, []
    while not done:
        t0 = time.perf_counter()
        actions = ctrl.act(obs)
        t_act += time.perf_counter() - t0
        if log_decisions:
            for a in env.agent_ids:
                decisions.append({"t": env.sumo_env.sim_step, "agent": a, "action": actions[a],
                                  "phase_before": env.sumo_env.traffic_signals[a].green_phase,
                                  **dict(zip(env.feature_names, map(float, obs[a])))})
        obs, _, done, _ = env.step(actions)
    m = env.episode_metrics()
    m["ms_per_decision"] = 1000 * t_act / (env.steps * len(env.agent_ids))
    return (m, decisions) if log_decisions else m
```

- `reset` writes the route file for this scenario and seed and restarts SUMO; `ctrl.reset()` clears baseline timers.
- The timer wraps only `ctrl.act`, so SUMO's time is excluded. `perf_counter` is a high-resolution monotonic clock.
- Dividing by steps x 4 gives ms per agent decision. MAPPO decides all four agents in one batched pass, so its figure is batch time divided by four.
- `log_decisions` serves Member 6's XAI; evaluation does not use it. The step reward is ignored because the environment accumulates it.

### 2.3 Where KPIs and reward come from

Member 1's environment, but you must know it. `code/traffic_rl/env/traffic_env.py`, line 204 inside `step` (lines 193 to 212):

```python
        self.reward_sum += sum(rew.values())  # local reward only, so episode reward is comparable across methods
        if self.coop > 0:
            rew = {a: rew[a] + self.coop * float(np.mean([rew[n] for n in self.neighbours(a)])) for a in self.agent_ids}
```

In evaluation the cooperative term never exists: `evaluate_all` builds the environment with `coop_reward` at its default 0.0. Line 204 is a second guard, since it sums the reward before the term would be added. So `cumulative_reward` is the same quantity for all five methods, baselines included. `episode_metrics` (lines 232 to 249) parses `tripinfo.xml`, drops the `incident` car, counts arrived vehicles, and returns the KPIs of section 1.1. A switch is counted only if the requested phase differs from the current green and minimum green plus yellow has passed.

<div class="box warn" markdown="1">
**Honest point about the reward panel.** MAPPO trains on its local reward plus 0.5 x the neighbours' mean, and its logged training reward includes that term: at similar waiting times it is about 1.5 times IDQN's and MAPPO-noComm's in every scenario. The axis label in `plots.py` says so: "Training reward (MAPPO includes its 0.5x neighbour term)". So MAPPO's training reward curve is not on the same scale as IDQN's. Since the objectives differ, curves are compared on waiting time and the reward panel is secondary. The website's Reward toggle has no caption, so say this aloud if you show it.
</div>

### 2.4 The experiment loop

`evaluate.py`, lines 82 to 102:

```python
def evaluate_all(seeds=(100, 101, 102), methods=METHODS, scenarios=SCENARIOS, seconds=3600, log=print):
    env = TrafficEnv(comm=True, episode_seconds=seconds)
    rows = []
    for method in methods:
        ctrl = load_controller(method, env)
        for sc in scenarios:
            for seed in seeds:
                m = run_episode(env, ctrl, sc, seed)
                m["method"] = method
                rows.append(m)
                log(f"{method:13s} {sc:9s} seed={seed} wait={m['avg_waiting_time']:6.1f}s "
                    f"travel={m['avg_travel_time']:6.1f}s thr={m['throughput']}")
    df = pd.DataFrame(rows)
    RESULTS.mkdir(exist_ok=True)
    old = RESULTS / "eval_results.csv"
    if old.exists():  # keep previously evaluated methods, replace the re-evaluated ones
        prev = pd.read_csv(old)
        df = pd.concat([prev[~prev.method.isin(methods)], df], ignore_index=True)
    df.to_csv(old, index=False)
    summary_tables(df)
    return df
```

- The current source has `seeds=(1000, 1001, 1002)`; the quote above shows an older default. 5 x 4 x 3 = 60 one-hour runs, one row each. Every method sees the same (scenario, seed) pairs: a paired design, so differences come from the controller, not the traffic.
- The merge lets you re-evaluate one method (`python main.py evaluate --methods MAPPO`) without re-running the other 48 episodes. Caveat: keep the same seeds and length, or the table mixes protocols.

`summary_tables` (lines 105 to 133) writes `eval_summary.csv` (mean and std of every KPI per scenario and method) and `eval_tables.md`: one "mean ± std" table per scenario, then an overall table with the mean over all 12 runs of each method, the change in waiting time versus fixed-time, and ms per decision. Change = 100 x (method wait minus fixed wait) / fixed wait, so **negative means less waiting** (IDQN: -21.8%).

### 2.5 Convergence analysis

`code/traffic_rl/evaluation/plots.py`, lines 32 to 42, inside `training_curves`:

```python
        # convergence: first episode where the smoothed waiting time stays within 10% of its final level
        s = smooth(df.avg_waiting_time)
        final = s[-10:].mean()
        within = np.abs(s - final) <= 0.10 * final
        ep = next((i for i in range(len(s)) if within[i:].all()), len(s) - 1)
        conv[name] = {"episodes_to_converge": int(ep), "final_avg_wait": float(final),
                      "first10_avg_wait": float(df.avg_waiting_time[:10].mean()),
                      # equal-budget comparison: every method has at least 100 episodes
                      "wait_at_ep100": float(df.avg_waiting_time[df.episode.between(90, 99)].mean()),
                      "last10_reward_std": float(df.cumulative_reward[-10:].std()),
                      "training_time_min": float(df.wall_time_s.iloc[-1] / 60)}
```

- `smooth` (line 15) is a trailing 10-episode rolling mean with `min_periods=1`.
- `within` marks episodes inside the ±10% band; `within[i:].all()` asks "inside from i to the end?". The first such i is the answer; if none, the last episode.
- `first10_avg_wait` against `final_avg_wait` shows how much was learned. Our values: IDQN converged at episode 84 of 100, MAPPO at 299 of 300 and MAPPO-noComm at 290 of 300, so both MAPPO variants only settled at the very end.
- `wait_at_ep100` is the raw mean over episodes 90 to 99, the equal-budget point (IDQN 100 episodes, MAPPO 300). It is in `convergence.csv` and the API (IDQN 37.2 s, MAPPO 38.5 s, MAPPO-noComm 83.9 s), but the Results page does not show it.
- `last10_reward_std` partly reflects scenario variety, not only instability.
- `training_time_min` uses the last `wall_time_s`, the total written at the final save.

The function also draws `training_curves.png`: faint raw curves plus bold moving averages, reward left, waiting time right. `kpi_bars` (lines 51 to 67) draws a 2 x 2 grid (wait, travel, throughput, halted vehicles), scenarios on the x axis, five bars each with one-std error bars. `improvement_heatmap` (lines 70 to 83) shows the reduction in waiting time per method and scenario (plus = better, the opposite sign of the tables), red to green, colour clipped at ±60% while the cell text shows the true value.

### 2.6 The command line

`code/main.py` has one subcommand per step: `train` (`--algo dqn|ppo`, `--episodes` default 60, `--seconds` default 1800, `--no-comm`), `evaluate` (`--seeds` default 3 giving 1000 onwards, `--seconds` default 3600, `--methods`), `plots`, `explain`, `demo`, `export-web`, `serve` (`--port` 8000). Handlers import their modules only when called, so `plots` never starts a simulation. In `cmd_train` the `save` callback writes the model and training CSV every 20 episodes and at the end, adding `wall_time_s`; a crash loses at most 20 episodes. MAPPO gets `coop_reward=0.5` only when communication is on.

### 2.7 The REST API

`code/traffic_rl/server/api.py` is FastAPI. One shared environment is created lazily (`comm=True`, `record_vehicles=True`); controllers and SHAP explainers are cached per method; CORS is open so the Next.js dev server can call it; a global `LOCK` (line 29) ensures one SUMO simulation at a time, because there is one environment and one TraCI connection.

| Endpoint | Lock | Returns |
|---|---|---|
| `GET /api/health` | no | `{"ok": true}` |
| `GET /api/meta` | yes | `bbox`, `lanes` (shapes), `tls`, `agents`, `approaches`, `phases`, `feature_names`, `scenarios`, `methods` |
| `GET /api/results` | no | `eval`, `summary`, `training`, `convergence`, `xai`, `rules`, `shap_global` |
| `POST /api/simulate` | yes | one live episode: `frames`, `decisions`, `series`, `metrics` |
| `POST /api/explain` | yes | SHAP, scores, counterfactual and text for one state |
| `GET /api/xai/{name}` | no | PNG from `results/xai/` |

`/api/results` only reads files, so it stays fast during a simulation. Validation, lines 151 to 156 and 183 to 188:

```python
class SimRequest(BaseModel):
    method: str = "MAPPO"
    scenario: str = "peak"
    seed: int = Field(7, ge=0, le=10_000)
    seconds: int = Field(600, ge=120, le=3600)
    explain: bool = True

@app.post("/api/simulate")
def api_simulate(r: SimRequest):
    if r.method not in METHODS or r.scenario not in SCENARIOS:
        raise HTTPException(400, "unknown method or scenario")
    with LOCK:
        return simulate(r.method, r.scenario, r.seed, r.seconds, r.explain)
```

- Pydantic rejects wrong types or out-of-range values with HTTP 422; we add 400 for unknown names. The 3600 s cap limits how long one request blocks the server.
- `with LOCK`: a second request waits instead of corrupting the running simulation.
- `/api/explain` accepts only the three learning methods, checks agent id and observation length, clips values to [0, 1]; with `shap: false` it returns only action scores (fast path for what-if sliders).
- `/api/xai/{name}` resolves the path and refuses anything outside `results/xai` or not `.png`, blocking path traversal.

**JSON formats** (typed in `web/src/lib/types.ts`). One `eval` row:

```json
{"scenario": "peak", "seed": 1000, "method": "MAPPO",
 "avg_waiting_time": <float>, "avg_travel_time": <float>, "avg_time_loss": <float>,
 "throughput": <int>, "avg_queue": <float>, "cumulative_reward": <float>,
 "switches_per_hour": <float>, "ms_per_decision": <float>}
```

`training` maps method to rows `{episode, scenario, cumulative_reward, avg_waiting_time, avg_travel_time, throughput}`; `convergence` maps method to the dictionary of 2.5. A simulation is `{method, scenario, seed, seconds, frames, decisions, series, metrics}`; a frame is `{t, lights: {id: {phase, phase_name, yellow, state, queue}}, vehicles: [[id, x, y, heading, stopped, broken], ...]}`; a decision is `{t, agent, action, phase_before, obs, scores?, explanation?}`; a series point is `{t, stopped, mean_wait}`. Vehicles are arrays, not objects, to keep replays small. `clean()` converts NumPy types and turns NaN into `null`, since NaN is not valid JSON.

### 2.8 Static export and offline mode

`code/traffic_rl/server/export.py`, lines 12 to 27:

```python
def export_all(seconds=600, seed=7):
    WEB_DATA.mkdir(parents=True, exist_ok=True)
    (WEB_DATA / "meta.json").write_text(json.dumps(network_meta()))
    (WEB_DATA / "results.json").write_text(json.dumps(load_results()))
    sims = WEB_DATA / "sims"
    sims.mkdir(exist_ok=True)
    for method in ("MAPPO", "IDQN", "Actuated", "Fixed-time"):
        for sc in SCENARIOS:
            print(f"exporting {method} / {sc}")
            d = simulate(method, sc, seed, seconds, explain_switches=method in ("MAPPO", "IDQN"))
            (sims / f"{method}_{sc}.json").write_text(json.dumps(d, separators=(",", ":")))
    figs = WEB_DATA / "figures"
    figs.mkdir(exist_ok=True)
    for p in list((RESULTS / "figures").glob("*.png")) + list((RESULTS / "xai").glob("*.png")):
        shutil.copy(p, figs / p.name)
    print(f"static data written to {WEB_DATA}")
```

The export calls the same functions as the API (`network_meta`, `load_results`, `simulate`), so static files have exactly the live format and the website needs no special case. It writes 16 replays (4 methods x 4 scenarios, 600 s; the current source uses seed 3000, the quote above shows an older seed 7; MAPPO-noComm has no replay), with explanations at every switch of the two learning methods, and copies all figures. The current source also calls `export_policies()`, which writes the weights of IDQN, MAPPO and MAPPO-noComm so the What-if lab runs in the browser. Compact separators shrink the files.

`web/src/lib/api.ts` lines 9 to 16 call `/api/health` once with a 1.5 s timeout. If it answers, the site uses the backend; otherwise it reads `/data/meta.json`, `/data/results.json` and `/data/sims/<method>_<scenario>.json`. Offline, `/api/explain` is replaced by `explainOffline` in `web/src/lib/policy.ts`, which runs the exported policy and a sampled SHAP estimate in the browser.

### 2.9 The Results page

`code/web/src/app/results/page.tsx`. A helper `meanStd` (lines 21 to 26) computes the mean and the sample std with divisor n minus 1, the same as pandas. The page computes all statistics from the raw `eval` rows, not the precomputed `summary`, so there is one source of truth. Lines 36 to 53:

```tsx
  const overall = useMemo(() => {
    const fixed = evalRows.filter((r) => r.method === "Fixed-time");
    const fw = fixed.length ? meanStd(fixed, "avg_waiting_time").m : NaN;
    return methods.map((m) => {
      const rows = evalRows.filter((r) => r.method === m);
      const w = meanStd(rows, "avg_waiting_time").m;
      return {
        method: m,
        wait: w,
        imp: ((fw - w) / fw) * 100,
        travel: meanStd(rows, "avg_travel_time").m,
        thr: meanStd(rows, "throughput").m,
        sw: meanStd(rows, "switches_per_hour").m,
        ms: rows.reduce((a, r) => a + r.ms_per_decision, 0) / rows.length,
      };
    });
  }, [evalRows, methods]);
  const best = overall.reduce((b, r) => (!b || r.wait < b.wait ? r : b), null as (typeof overall)[number] | null);
```

- `imp` is the heat-map formula in `plots.py` (`evaluate.py` now writes the opposite sign); `useMemo` recomputes only when data changes; `best` (lowest wait) is highlighted.
- **Sign convention:** line 137 prints `-X%` when `imp` is positive. The website and `eval_tables.md` show the change in waiting time (minus = better, green); only the heat-map shows the reduction (plus = better).
- The per-scenario panel (data built in lines 55 to 63) switches between five KPIs, with a Recharts `ErrorBar` of one std (line 169) and a "lower/higher is better" hint.
- The training panel re-applies a 10-episode moving average and toggles waiting time and reward; the convergence panel shows convergence episode, first-10 versus final wait, and training minutes. Empty states name the command to run.

## 3. Design decisions and rejected alternatives

| Decision | Chosen | Rejected, and why |
|---|---|---|
| Seeds | 3 per scenario, 60 one-hour runs | 10 to 30 seeds would tighten intervals, but each run is a full CPU simulation; we preferred four scenarios over many seeds of one. `--seeds` makes more a one-flag change. |
| Statistics | mean ± std, paired design, careful wording | A t-test with n = 3 has almost no power, and Wilcoxon cannot reach p below 0.05 with 3 pairs. With more seeds, a paired t-test on the same pairs is right. |
| Data | synthetic Poisson demand in SUMO | Real detector data needs a matching network, calibration and cleaning. Simulation lets us create surges and incidents on purpose and repeat them exactly. |
| Reward | local reward only | Logging MAPPO's cooperative reward would make it incomparable. |
| Lengths | 3600 s evaluation, 1800 s training | Short training episodes give more episodes per CPU hour; long evaluation covers the whole profile with less noise. Scenarios scale with T. |
| Budgets | IDQN 100, MAPPO 300, plus `wait_at_ep100` | Equal retraining did not fit the time; an equal-budget point is the honest compromise. |
| Hosting | static export plus optional local backend | An online dashboard needs a server with SUMO and fails if the network fails on exam day. |
| Concurrency | one global lock | A worker pool is unnecessary for a single-user demo. |

## 4. Connections to neighbouring members

- **Member 1:** your KPIs come from `episode_metrics()` and `step()`: write-unfinished, the excluded incident car, the local `reward_sum`, seeding in `reset`.
- **Members 2 and 3:** the interface is loading and running deterministically: `IDQN(ids, 14, 4).load(...)`, `MAPPO(ids, obs_dim, 4).load(...)`, `act(obs, greedy=True)`. Their `train_*.csv` files feed your curves and convergence table; they present them on your Results page.
- **Member 4:** `LocalView` exists for the ablation; the baselines come through `load_controller`. Their simulator page consumes your `/api/simulate` output and `sims/*.json`.
- **Member 6:** `run_episode(log_decisions=True)` records decisions; `/api/explain` and `/api/simulate` call her `explain_decision` and `ShapExplainer`; `load_results` forwards her report, rules and global SHAP.

## 5. Results

**How to read them.** Start per scenario: in `kpi_comparison.png` and the tables, compare each learning method with Fixed-time and Actuated and check whether the gap exceeds the error bars. The heat-map condenses this into one percentage per cell (green = less waiting than fixed-time). For learning, read the waiting-time panel of `training_curves.png` with `convergence.csv` and `wait_at_ep100`. For communication, compare only MAPPO with MAPPO-noComm.

![Training curves](code/results/figures/training_curves.png)

![KPI comparison per scenario](code/results/figures/kpi_comparison.png)

![Waiting-time reduction versus fixed-time](code/results/figures/improvement_heatmap.png)

{{file:code/results/results_snapshot.md}}

<div class="box key" markdown="1">
**How to talk about any number:** give the direction (better or worse than fixed-time and actuated), the size relative to the spread, and whether it holds in every scenario. Example: "In scenario X, method A waits less than fixed-time by more than the seed-to-seed spread; with three seeds that is a strong indication, not a proof."
</div>

## 6. Discussion questions with model answers

<div class="qa" markdown="1"><p class="q">Which evaluation methods did you use, and why more than one?</p><div class="a" markdown="1">Four: traffic KPIs from SUMO tripinfo, average cumulative reward, convergence analysis of training curves, and execution time. One metric alone misleads: the reward is our own proxy, waiting time alone could hide lower throughput, and a good controller is useless if training never settles or decisions are too slow. Waiting time is the main KPI because drivers feel it and the baselines have no reward.</div></div>

<div class="qa" markdown="1"><p class="q">How is the cumulative reward comparable when MAPPO uses a cooperative reward?</p><div class="a" markdown="1">In evaluation the environment is built with `coop_reward` 0.0, so every controller, baselines included, is scored on the same local reward of all four agents. As a second guard, `TrafficEnv.step` line 204 sums the reward before any cooperative term. During training MAPPO's reward includes the neighbour term, which is why training curves are compared on waiting time.</div></div>

<div class="qa" markdown="1"><p class="q">Then why compare training curves on waiting time instead of reward?</p><div class="a" markdown="1">The methods optimise different objectives, and every training episode draws a random scenario, so the reward scale jumps. Waiting time is the KPI we care about and has a clear meaning. The reward panel is secondary.</div></div>

<div class="qa" markdown="1"><p class="q">Describe your experimental protocol.</p><div class="a" markdown="1">Five controllers, four scenarios, seeds 1000, 1001, 1002, one-hour episodes: 60 runs. Every controller sees the same scenario-seed pairs, a paired comparison. Learning agents act greedily. Per scenario and method we report mean and sample std; then an overall mean over twelve runs and the change in waiting time versus fixed-time.</div></div>

<div class="qa" markdown="1"><p class="q">Why multiple seeds and multiple scenarios?</p><div class="a" markdown="1">One episode is one random sample of Poisson traffic, so one seed can be lucky; several show the spread. A controller can be good in light traffic and bad under an incident, and an average hides that, so we report per scenario first.</div></div>

<div class="qa" markdown="1"><p class="q">Are the evaluation seeds really held out?</p><div class="a" markdown="1">Yes. Training used the episode number as seed: 0 to 99 for IDQN, 0 to 299 for the MAPPO variants. Evaluation uses 1000, 1001 and 1002, so no evaluation episode shares a seed with training, and the Results page's phrase "unseen random seeds" is accurate. Explanations use seed 2000 and the demo and web export 3000, also outside training.</div></div>

<div class="qa" markdown="1"><p class="q">Why 3600 s in evaluation but 1800 s in training?</p><div class="a" markdown="1">Training wants many episodes per CPU hour; evaluation wants long, low-noise runs over the whole demand profile. Scenarios are defined as fractions of the length, so both contain every phase. It also tests stability beyond the trained horizon.</div></div>

<div class="qa" markdown="1"><p class="q">Why deterministic policies at test time?</p><div class="a" markdown="1">Exploration is a training tool. We measure the learned policy, so IDQN takes the argmax of Q and MAPPO of its logits. The only randomness left is traffic, fixed by the seed, so results are reproducible.</div></div>

<div class="qa" markdown="1"><p class="q">What does write-unfinished change?</p><div class="a" markdown="1">Without it SUMO writes only arrived vehicles, so cars stuck at the end vanish and a jam-causing controller looks better. With it, unfinished vehicles enter the wait, travel and time-loss means with the time so far. Throughput still counts only arrivals.</div></div>

<div class="qa" markdown="1"><p class="q">With three seeds, how confident can you be, and why no statistical test?</p><div class="a" markdown="1">Limited. SE is std over the square root of 3; a 95% interval uses t of about 4.3, so roughly mean ± 2.5 std. A test with n = 3 has little power, and Wilcoxon cannot even reach p below 0.05, so a p-value would only look rigorous. We trust a result when the gap is large relative to the spread and consistent across scenarios.</div></div>

<div class="qa" markdown="1"><p class="q">How exactly do you define convergence?</p><div class="a" markdown="1">Smooth per-episode waiting time with a 10-episode moving average, take the mean of the last ten smoothed values as the final level, and find the first episode after which the curve stays within ±10% of it until the end. `plots.py`, lines 32 to 36.</div></div>

<div class="qa" markdown="1"><p class="q">What are the weaknesses of that criterion?</p><div class="a" markdown="1">It is relative to the final level, so it says when learning stopped changing, not whether the level is good; read it with `final_avg_wait`. The band and window are choices. A curve that never stays in the band returns the last episode. MAPPO's value, 299 of 300, means that by this rule it only settled at the very end.</div></div>

<div class="qa" markdown="1"><p class="q">IDQN trained 100 episodes, MAPPO 300. Is that fair?</p><div class="a" markdown="1">Not fully, and we say so. `convergence.csv` contains `wait_at_ep100`, the mean waiting time over episodes 90 to 99, where both had the same experience: IDQN 37.2 s, MAPPO 38.5 s, MAPPO-noComm 83.9 s (noComm had a spike there). The final evaluation compares controllers as delivered; the equal-budget point compares learning speed.</div></div>

<div class="qa" markdown="1"><p class="q">How do you measure execution time?</p><div class="a" markdown="1">In `run_episode`, `time.perf_counter()` wraps only `ctrl.act(obs)`; the sum is divided by steps times four agents. So it is controller computation per agent decision, without SUMO. With a decision every 5 s, milliseconds are far within real time. Training cost is reported separately as wall-clock minutes, which are rough because runs shared the CPU.</div></div>

<div class="qa" markdown="1"><p class="q">Why compare with fixed-time and actuated?</p><div class="a" markdown="1">Without baselines we cannot say learning helps at all. Fixed-time is what most real lights run, so it is the reference. Actuated already reacts to traffic, so it is the natural classical competitor. In our results it is not strong: overall it is level with Fixed-time (-0.9%), best only in off_peak, and worse than Fixed-time in peak and incident.</div></div>

<div class="qa" markdown="1"><p class="q">How does the evaluation show whether communication helps?</p><div class="a" markdown="1">MAPPO and MAPPO-noComm share algorithm, critic and budget; only the neighbour features and the cooperative reward differ, and both are removed together, so the comparison tests the pair, not each part. We expected the incident scenario, with spill-back between J1 and J2, to show it most, but in off_peak, peak and incident the two are within about 1 s (incident: noComm 31.5 s, MAPPO 32.7 s). The only large gap is surge: MAPPO gridlocked on one seed (1001), noComm on two (1000 and 1001), 87 s against 225 s mean wait. With 3 seeds and standard deviations of 77 s and 163 s that is a hint, not a significant result.</div></div>

<div class="qa" markdown="1"><p class="q">How does a 14-feature model run in an 18-feature environment?</p><div class="a" markdown="1">`LocalView` passes `o[:14]`. The environment appends the four neighbour queues at the end, so the first 14 values are the local features. All five methods then share one environment and the same seeds.</div></div>

<div class="qa" markdown="1"><p class="q">How do you read the heat-map and the website's "vs fixed-time" column?</p><div class="a" markdown="1">The heat-map shows the reduction: plus and green are better; colours saturate at ±60% but the text is exact. `eval_tables.md`, the snapshot and the website show the change in waiting time, so the same improvement has a minus sign: IDQN's -21.8% is a 21.8% reduction.</div></div>

<div class="qa" markdown="1"><p class="q">How do all components fit together?</p><div class="a" markdown="1">One CLI, `main.py`, runs train, evaluate, plots, explain, demo, export-web and serve, all sharing `TrafficEnv`, `load_controller`, `models/` and `results/`. The backend imports the same loader, environment and XAI functions, so the website runs exactly the code behind the report. The export reuses the API functions, so offline and live data share one format.</div></div>

<div class="qa" markdown="1"><p class="q">Walk me through the REST API.</p><div class="a" markdown="1">`GET health` for liveness, `GET meta` for geometry, agents, phases, features, scenarios and methods, `GET results` for evaluation rows, curves, convergence and XAI reports, `POST simulate` for one live episode with frames, decisions, series and KPIs, `POST explain` for SHAP and a counterfactual, `GET xai/{name}` for images. Pydantic validates inputs, unknown names give 400.</div></div>

<div class="qa" markdown="1"><p class="q">Why the lock, and why is `/api/results` outside it?</p><div class="a" markdown="1">There is one SUMO instance and one TraCI connection; two simulations would interleave steps and corrupt both. `meta`, `simulate` and `explain` touch it, so they lock. `results` only reads files, so it answers during a simulation.</div></div>

<div class="qa" markdown="1"><p class="q">What if the backend is not running during the demo?</p><div class="a" markdown="1">The site's health check times out after 1.5 s and it loads `/data/meta.json`, `/data/results.json` and the 16 exported replays, and the What-if lab runs the exported policies in the browser. What is lost is running new SUMO episodes, other seeds and durations, and MAPPO-noComm replays. That is why we chose a static export over an online dashboard: no server, no network needed.</div></div>

<div class="qa" markdown="1"><p class="q">How do you check the system works end to end?</p><div class="a" markdown="1">`tests/test_smoke.py` generates routes for every scenario, runs short episodes with the baselines and an untrained MAPPO, and checks observation shape, range [0, 1] and sane metrics. Then `evaluate` loads every trained model through the same loader the backend uses, and the website shows the exported results.</div></div>

<div class="qa" markdown="1"><p class="q">If MAPPO waits less than actuated but switches more often, how do you interpret it?</p><div class="a" markdown="1">Lower waiting is the goal, so MAPPO serves drivers better despite paying more yellow time; our guess, not measured, is that it gains by reacting faster. In our data this is the case in peak (37.0 s against 61.2 s, about 238 against 219 switches/h) and incident (32.7 s against 48.9 s), but not in off_peak, where Actuated waits least, and not in surge, where MAPPO's mean is worse (87.1 s against 48.0 s) because of its gridlocked seed. Frequent switching can be less predictable, so we check Member 6's flip analysis: on the peak run MAPPO made 22 to 50 quick flips per junction, IDQN 80 to 120.</div></div>

<div class="qa" markdown="1"><p class="q">The evaluation merges into `eval_results.csv`. What is the risk?</p><div class="a" markdown="1">Re-evaluating one method with other seeds or length replaces its rows but keeps the old ones of the others, mixing protocols. The merge saves re-running 48 episodes after retraining one method; keep settings identical.</div></div>

<div class="qa" markdown="1"><p class="q">What would you improve with more time?</p><div class="a" markdown="1">More evaluation seeds, paired t-tests and intervals, equal budgets, several training runs per algorithm (one training run is itself one sample), time loss in `eval_tables.md` and per-junction KPIs, and a larger or real-calibrated network.</div></div>

<div class="pagebreak"></div>

## 7. Cheat sheet

<div class="grid2" markdown="1">
<div class="box key" markdown="1">
**Protocol**

- 5 methods: Fixed-time, Actuated, IDQN, MAPPO-noComm, MAPPO
- 4 scenarios: off_peak, peak, surge, incident
- seeds 1000, 1001, 1002 (`--seeds N`: 1000 onwards)
- 3600 s evaluation, 1800 s random-scenario training
- greedy policies, same pairs for all methods
- mean ± sample std per scenario; overall = mean of 12 runs
</div>
<div class="box key" markdown="1">
**Evaluation methods**

1. KPIs (tripinfo + write-unfinished): wait, travel, time loss, throughput, queue, switches/h
2. Cumulative reward: local only in evaluation (`coop_reward` 0.0, line 204 guard); MAPPO's training reward includes the 0.5 term
3. Convergence: 10-episode average within 10% of final level; `wait_at_ep100` = mean of episodes 90 to 99
4. Execution time: `ctrl.act` per agent decision, no SUMO; training minutes
</div>
</div>

<div class="grid2" markdown="1">
<div class="box" markdown="1">
**Formulas**

- heat-map reduction = 100 x (fixed wait minus wait) / fixed wait; tables' change = 100 x (wait minus fixed wait) / fixed wait
- SE = s / sqrt(n); 95% CI = m ± t x SE, t about 4.30 for n = 3
- switches/h = mean switches per light x 3600 / T
- ms/decision = 1000 x act time / (steps x 4)
</div>
<div class="box" markdown="1">
**API and website**

- health, meta (lock), results (no lock), simulate (lock, seed 0 to 10000, 120 to 3600 s), explain (lock, learners only), xai/{name} (PNG only)
- fallback: 1.5 s health check, else `/data/*.json`
- export: 4 methods x 4 scenarios, 600 s, seed 3000; browser policies for IDQN, MAPPO, MAPPO-noComm
- website and tables show change (minus = better); heat-map shows reduction (plus = better)
</div>
</div>

<div class="box warn" markdown="1">
**Say it before they ask:** unequal budgets, hence `wait_at_ep100`. MAPPO gridlocked on surge seed 1001 and MAPPO-noComm on seeds 1000 and 1001, which dominates their overall means. Only 3 seeds, so no significance claims. Simulation with synthetic demand. Wall-clock times are rough. Time loss is only in the snapshot's overall table.
</div>
