<div class="cover"><div class="kicker">Study guide, Member 1</div><h1>The Traffic Environment and the MDP</h1><p class="sub">SUMO network, demand scenarios, observation, action, reward and episode metrics for the Intelligent Adaptive Traffic Signal Control project</p><div class="meta">Mahmoud Gamal Talaat</div></div>

<div class="pagebreak"></div>

## Your part in one paragraph

You built the world every agent lives in: the SUMO 2 x 2 network, the four demand scenarios, and the multi-agent class `TrafficEnv` on top of SUMO-RL. It defines what each traffic-light agent **sees** (14 local numbers, plus 4 neighbour numbers with communication), what it can **do** (pick one of 4 green phases every 5 s, with a 3 s yellow and 10 s minimum green enforced) and what it is **paid** (a negative reward from queued cars and their waiting time). At episode end your code turns SUMO's trip records into the team's KPIs. You also own the website's Overview page, which replays a pre-recorded MAPPO simulation.

### What you must be able to do in the discussion

- Draw the grid with junctions 1, 2, 5, 6 and their neighbours.
- Explain SUMO and TraCI, why we use a TraCI socket, and why `SumoEnvironment(single_agent=False)` instead of the PettingZoo wrapper.
- Write S, A, P, R, gamma and explain why it is really a Dec-POMDP / Markov game.
- Name all 14 (or 18) features and their normalisation; explain how approach queues are computed.
- Explain the phases, the 5 s / 3 s / 10 s timings and why the earliest switch is 15 s after a change.
- Defend the reward's form and scale, and tell the switching-penalty story honestly.
- Explain Poisson arrivals, the four scenarios, `mixed` seeding, 1800 s vs 3600 s, `time_to_teleport`, and the tripinfo KPIs with `write-unfinished`.
- Explain the per-lane speed-up (16.8 s to 6.1 s) and defend the design against alternatives.

{{file:docs/src/_system_overview.md}}

## Theory you need

### Reinforcement learning in one loop

An agent observes a state `s_t`, chooses an action `a_t`, the environment moves to `s_{t+1}` and returns a reward `r_t`. The agent wants a policy `pi(a | s)` that maximises the expected **discounted return**

```
G_t = r_t + gamma * r_{t+1} + gamma^2 * r_{t+2} + ...   (0 <= gamma < 1)
```

Both algorithms use `gamma = 0.95` (in `agents/dqn.py` and `agents/ppo.py`). The agent "looks ahead" about `1 / (1 - gamma) = 20` decisions, and one decision is 5 s, so it cares about the next 100 s of traffic: one or two signal cycles, the right time scale for a traffic light.

The value functions are

```
V(s)   = E[ G_t | s_t = s ]
Q(s,a) = E[ G_t | s_t = s, a_t = a ]
Bellman optimality:  Q*(s,a) = E[ r + gamma * max_a' Q*(s',a') ]
Q-learning update:   Q(s,a) <- Q(s,a) + alpha * ( r + gamma * max_a' Q(s',a') - Q(s,a) )
```

Member 2 learns `Q`, Member 3 learns `pi` and `V`. Your job is to define `s`, `a` and `r` so that these equations mean something.

### The MDP and why ours is not a plain MDP

A Markov Decision Process is the tuple `(S, A, P, R, gamma)`:

| Symbol | Meaning in general | In our project |
|---|---|---|
| S | set of states | the full microscopic SUMO state: every car's position, speed, route, and every signal's phase and timer |
| A | set of actions | per agent: `{0,1,2,3}` = `NS_through, NS_left, EW_through, EW_left`; joint action is one choice per junction, so 4^4 = 256 joint actions |
| P(s' given s, a) | transition probabilities | SUMO advancing 5 s; random because of Poisson arrivals and driver imperfection (`sigma="0.5"`) |
| R(s, a) | reward | per agent: `-(queued + wait/100) / 10` on its own incoming lanes |
| gamma | discount | 0.95 |

The **Markov property** says the next state depends only on the current state and action. The full SUMO state is Markov, but agent `i` only gets an observation `o_i` (14 or 18 numbers), so each agent faces a **POMDP**. With four agents acting at once on one road network, the formal model is multi-agent:

- **Markov game (stochastic game):** `(N, S, {A_i}, P, {R_i}, gamma)`, with one reward function per agent. This fits IDQN, where each agent gets its own local reward.
- **Dec-POMDP:** agents get only local observations `o_i = O_i(s)` and share one team objective. Our rewards are local but strongly aligned (a queue at one junction becomes arrivals at the next), and MAPPO's mix `r_i + 0.5 * mean(r_neighbours)` brings it closer to a cooperative Dec-POMDP. The precise name is a **partially observable stochastic game with cooperative, local rewards**.

Two consequences you must be able to say out loud:

1. **Non-stationarity.** For agent 1, agents 2, 5 and 6 are part of the environment. While they learn, the transitions agent 1 experiences change, so single-agent convergence guarantees no longer hold. IDQN ignores this; MAPPO tries to reduce it with a centralised critic.
2. **Partial observability.** The observation does not show cars still driving towards the junction, nor what the neighbour will do next. The neighbour-queue features give a little of that information.

### Poisson arrivals

A Poisson process with rate `lambda` (vehicles per second) has two equivalent descriptions:

```
number of arrivals in t seconds  ~  Poisson(lambda * t)
time between two arrivals        ~  Exponential(lambda),  mean 1/lambda
```

In SUMO, a `<flow>` with `period="exp(X)"` draws exponential headways with rate `X` per second. So `period="exp(0.033333)"` means on average one car every 30 s. Two useful facts:

- **Thinning:** if cars pick exits independently with fixed shares, each (entry, exit) stream is Poisson with rate `lambda * share`; `write_routes` writes one flow per pair with rate `rate * share / 3600`.
- **Superposition:** independent Poisson streams add up to a Poisson stream, so each entry still gets its full rate.

Poisson is the standard model for independent drivers and gives realistic bunching, which a fixed plan cannot react to.

### Queues, waiting time and Little's law

A car is **halting** in SUMO when its speed is below 0.1 m/s. The **waiting time** of a car is the time it has spent halting. One key identity links queues to waiting:

```
sum over time of (number of halted cars) * dt  =  total vehicle-seconds spent halted
```

So keeping the queue small at every step minimises total waiting time. This is **Little's law** (`L = lambda * W`: average queue = arrival rate x average wait), and it is the main reason our reward uses the queue: the return of `-queue` is (up to discounting) minus the total delay.

### Traffic-signal vocabulary

- **Phase:** movements that get green together. **Protected left:** lefts get their own phase.
- **Yellow:** clearance between two greens; lost capacity. **Minimum green:** shortest safe green.
- **Spill-back:** a queue reaches back into the upstream junction. **Throughput:** finished trips. **Time loss:** travel time minus free-flow time.

## Deep dive into your code

### File 0: the network `code/traffic_rl/env/2x2.net.xml`

The network file is **byte-identical** to SUMO-RL's bundled grid (`sumo_rl/nets/2x2grid/2x2.net.xml`). We reused a tested benchmark on purpose instead of debugging our own geometry; say so honestly. Facts in the file:

- Four junctions of type `traffic_light` with ids `1` (300, 600), `2` (450, 600), `5` (300, 450), `6` (450, 450). The grid spacing is 150 m. Eight `dead_end` junctions around the border are where cars enter and leave.
- Every road has **2 lanes** and speed limit 13.89 m/s (50 km/h). Entry roads are 141.95 m long, internal links (between two lights) 133.90 m.
- Lane 0 has the right-turn and straight connections, lane 1 has the left turn only (see `<connection ... fromLane="1" ... dir="l">`).
- Junction 1's incoming lanes are listed in this order: `-v11` (from north), `h12` (from east), `v12` (from south), `-h11` (from west). Link indices 0-2, 3-5, 6-8, 9-11 are (right, straight, left) for N, E, S, W.

| Green index | State string | Links green | Our name |
|---|---|---|---|
| 0 | `GGrrrrGGrrrr` | 0,1 (N right+straight), 6,7 (S right+straight) | `NS_through` |
| 1 | `rrGrrrrrGrrr` | 2 (N left), 8 (S left) | `NS_left` |
| 2 | `rrrGGrrrrGGr` | 3,4 (E right+straight), 9,10 (W right+straight) | `EW_through` |
| 3 | `rrrrrGrrrrrG` | 5 (E left), 11 (W left) | `EW_left` |

The file's `<tlLogic>` durations (33 s, 3 s, 6 s) **never run**: SUMO-RL's `_build_phases` keeps only the green states, generates a yellow for every ordered pair of greens, and installs a new program, so the light changes only when a controller says so. The phase order in `feature_names` (and in `PHASES` in `xai/explain.py`) is hard-coded and matches this green order; `_phase_label` (below) also derives a name from each green state for the snapshot labels.

### File 1: `code/traffic_rl/env/scenarios.py`

**Constants (lines 18-33).** `ENTRIES` maps each of the 8 entry edges to its side and its straight-through exit; `U_TURN` gives the same-side exit, which is excluded; `STRAIGHT_SHARE = 0.6`.

**Demand profiles, `scenarios.py` lines 36-59:**

```python
def demand_profile(scenario: str, T: int, rng: random.Random):
    """Return a list of (begin, end, {entry_edge: vehicles_per_hour}) windows."""
    ns = [e for e, (d, _) in ENTRIES.items() if d in "NS"]
    ew = [e for e, (d, _) in ENTRIES.items() if d in "EW"]

    def level(ns_vph, ew_vph):
        return {**{e: ns_vph for e in ns}, **{e: ew_vph for e in ew}}

    if scenario == "off_peak":
        return [(0, T, level(200, 200))]
    if scenario == "peak":  # morning rush: north-south commuter flow dominates in the middle
        a, b = int(0.25 * T), int(0.75 * T)
        return [(0, a, level(300, 300)), (a, b, level(650, 300)), (b, T, level(350, 300))]
    if scenario == "surge":  # random burst on two random entries (e.g. a stadium emptying)
        start = rng.randint(int(0.2 * T), int(0.5 * T))
        end = start + int(0.25 * T)
        hot = rng.sample(list(ENTRIES), 2)
        burst = level(300, 300)
        for e in hot:
            burst[e] += 700
        return [(0, start, level(300, 300)), (start, end, burst), (end, T, level(300, 300))]
    if scenario == "incident":  # moderate demand + a broken-down car blocks one lane (see write_routes)
        return [(0, T, level(380, 380))]
    raise ValueError(f"unknown scenario {scenario!r}, choose from {SCENARIOS}")
```

- `ns`/`ew` split the entries by axis; `level(ns_vph, ew_vph)` gives one rate to all NS entries and another to all EW entries.
- A scenario is a list of **time windows** `(begin, end, rates)`. Every boundary is a **fraction of T**, so the same scenario works for 1800 s training and 3600 s evaluation: the shape is stretched, not cut.
- `peak`: NS rises from 300 to 650 for the middle half (EW stays 300), then falls to 350.
- `surge`: start drawn uniformly in [0.2T, 0.5T], burst length 0.25T, two random entries get +700 veh/h. `rng` is seeded, so the same seed always gives the same surge.
- `incident`: constant 380 veh/h; the vehicle is added in `write_routes`. Unknown names raise an error.

**Writing the flows, `scenarios.py` lines 62-79:**

```python
def write_routes(scenario: str, seed: int, T: int, out_dir: Path) -> str:
    """Write the route file for (scenario, seed) and return its path."""
    rng = random.Random(seed)
    lines = ['<routes>',
             '  <vType id="car" accel="2.6" decel="4.5" sigma="0.5" length="5" minGap="2.5" maxSpeed="13.89"/>']
    k = 0
    for begin, end, vph in demand_profile(scenario, T, rng):
        for entry, rate in vph.items():
            straight = ENTRIES[entry][1]
            others = [x for x in EXITS if x not in (straight, U_TURN[entry])]
            shares = {straight: STRAIGHT_SHARE, **{x: (1 - STRAIGHT_SHARE) / len(others) for x in others}}
            for exit_edge, share in shares.items():
                per_sec = rate * share / 3600.0
                if per_sec <= 0:
                    continue
                lines.append(f'  <flow id="f{k}" type="car" begin="{begin}" end="{end}" from="{entry}" to="{exit_edge}" '
                             f'period="exp({per_sec:.6f})" departLane="best" departSpeed="max"/>')
                k += 1
```

- `rng = random.Random(seed)`: a private, seeded generator (used only by `surge`), so choices are reproducible and no other generator is disturbed.
- The `vType` is one car type: 2.6 m/s^2 acceleration, 4.5 m/s^2 deceleration, `sigma=0.5` (driver imperfection in SUMO's Krauss model, a second source of randomness), 5 m long, 2.5 m min gap, 13.89 m/s.
- `others` = all exits except straight and the U-turn (6 exits). `shares` gives 0.6 to straight and `0.4 / 6` to each other exit.
- `per_sec = rate * share / 3600.0` converts veh/h into veh/s per (entry, exit) pair: Poisson thinning.
- Each pair becomes a `<flow>` with `period="exp(per_sec)"` (Poisson arrivals). SUMO routes it from `from` to `to`; `departLane="best"` puts left-turners in the right lane, `departSpeed="max"` inserts at the highest safe speed.

**Incident and sorting, `scenarios.py` lines 80-93:**

```python
    if scenario == "incident":
        # A broken-down vehicle stops on the right lane of the 1->2 link for half of the episode.
        t0, dur = int(0.25 * T), int(0.5 * T)
        lines.append('  <vType id="broken" vClass="passenger" color="1,0,0" length="5"/>')
        lines.append(f'  <vehicle id="incident" type="broken" depart="{t0}" departLane="0" departPos="60">'
                     f'<route edges="-h12"/><stop lane="-h12_0" endPos="70" duration="{dur}"/></vehicle>')
    lines.append('</routes>')
    # SUMO wants vehicles/flows sorted by departure time
    body = sorted(lines[2:-1], key=lambda s: float(s.split('begin="')[1].split('"')[0]) if 'begin="' in s
                  else float(s.split('depart="')[1].split('"')[0]) if 'depart="' in s else -1)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{scenario}_s{seed}.rou.xml"
    path.write_text("\n".join(lines[:2] + body + lines[-1:]))
    return str(path)
```

- The incident is a **real vehicle** (id `incident`) that departs at 0.25T on `-h12` (J1 to J2, eastbound), lane 0, and has a scheduled `<stop>` at 70 m for 0.5T. Lane 0 is the straight/right lane, so through traffic must squeeze past in lane 1 and merge back: a real capacity loss with spill-back towards J1.
- SUMO needs route entries sorted by departure time, so the body is sorted by `begin=` or `depart=`; the extra `vType` gets key -1 and stays first. The file is written as `{scenario}_s{seed}.rou.xml` in the env's temp folder.

### File 2: `code/traffic_rl/env/traffic_env.py`

#### Start-up and the SUMO connection (lines 26-29)

**TraCI** (Traffic Control Interface) is SUMO's client/server API: Python sends commands ("advance one step", "halting cars on lane X?", "set this light to state Y") and SUMO answers.

Line 26 is `os.environ.setdefault("LIBSUMO_AS_TRACI", "1")`, commented "in-process SUMO, ~2x faster than a TraCI socket". **Be honest about this line.** `libsumo` (SUMO as an in-process C++ library) failed to install, and `import libsumo` fails in our virtual environment. With the variable set but libsumo missing, `traci` prints a warning and **falls back to the pure-Python client**, which runs SUMO as a separate process and talks over a TCP socket. So every SUMO call is a socket round trip; the "~2x" is the hoped-for libsumo gain, never measured, and the line is a leftover. Side effect: SUMO-RL picks its connection mode just by checking that the variable exists, so it uses the single default connection, which means **one simulation per Python process**. So parallel trainings must run as separate processes, and `server/api.py` has a lock ("one SUMO simulation at a time"). Lines 27-29 set `SUMO_HOME` from the pip `sumo` package (1.29), which SUMO-RL needs to import.

#### Mapping a lane to N/S/E/W (lines 42-49)

`_approach_of` compares the lane's first shape point with the junction position: if the horizontal offset is larger, the lane is from the east (`dx > 0`) or west, otherwise from the north (`dy > 0`, y points up) or south. No lane names are hard-coded.

#### The observation, `traffic_env.py` lines 55-70

```python
    def __call__(self):
        ts = self.ts
        meta = ts.env._meta.get(ts.id)
        if meta is None:  # very first observation, before lane metadata is built
            return np.zeros(self.observation_space().shape, dtype=np.float32)
        phase = [1.0 if ts.green_phase == i else 0.0 for i in range(ts.num_green_phases)]
        can_switch = [1.0 if ts.time_since_last_phase_change >= ts.min_green + ts.yellow_time else 0.0]
        elapsed = [min(ts.time_since_last_phase_change / GREEN_NORM, 1.0)]
        lane_q = dict(zip(ts.lanes, ts.get_lanes_queue()))  # halting vehicles / lane capacity, in [0,1]
        q = [np.mean([lane_q[l] for l in meta["lanes"][d]]) if meta["lanes"][d] else 0.0 for d in DIRS]
        w = []
        for d in DIRS:  # per-lane aggregates (2 SUMO calls per lane instead of one per vehicle)
            n = sum(ts.sumo.lane.getLastStepVehicleNumber(l) for l in meta["lanes"][d])
            total = sum(ts.sumo.lane.getWaitingTime(l) for l in meta["lanes"][d])
            w.append(min(total / n / WAIT_NORM, 1.0) if n else 0.0)
        return np.array(phase + can_switch + elapsed + q + w, dtype=np.float32)
```

`LocalObservation` plugs into SUMO-RL's `ObservationFunction` interface; SUMO-RL calls it for every signal `ts` at every decision.

- Lines 57-59: lane metadata only exists after `_build_meta`, but SUMO-RL computes one observation inside its own `reset` before that, so we return zeros once. `TrafficEnv.reset` recomputes (line 185), so agents never see that vector.
- Line 60, **phase one-hot (4):** 1 at the current green index.
- Line 61, **`can_switch` (1):** 1 if `min_green + yellow_time = 13` s have passed since the last change, exactly SUMO-RL's condition for accepting a switch.
- Line 62, **`elapsed_green` (1):** seconds since the last change / `GREEN_NORM = 60`, clipped at 1. The counter starts with the yellow, so it includes the 3 s yellow.
- Line 63: `get_lanes_queue()` gives, per lane, halting vehicles / lane capacity `length / (2.5 + mean vehicle length)`, clipped at 1. With 5 m cars that is `length / 7.5`, about 19 cars on an entry lane.
- Line 64, **`queue_N/S/E/W` (4):** the **mean of the two lane fractions** of the approach. `queue_N = 0.5` means the north approach is half full of stopped cars. A fraction, not a count.
- Lines 65-69, **`wait_N/S/E/W` (4):** summed lane waiting time on the approach / number of vehicles on it (moving cars count with zero wait) / `WAIT_NORM = 120` s, clipped at 1; 0 if empty. "Average current wait per car, in units of two minutes."
- Line 70: `4 + 1 + 1 + 4 + 4 = 14` numbers; `observation_space` declares `Box(0, 1, shape=(14,))`.

Normalising matters because networks train best on similar small ranges (a raw 200 s wait would dominate a one-hot), and SHAP values (Member 6) become comparable.

#### The reward, `traffic_env.py` lines 72-85

```python
    def observation_space(self):
        n = self.ts.num_green_phases + 2 + 2 * len(DIRS)
        return spaces.Box(0.0, 1.0, shape=(n,), dtype=np.float32)


def local_reward(ts):
    """Negative weighted sum of queue length and waiting time on the incoming lanes.

    No explicit switching penalty: every switch already costs a 3 s yellow (lost green time),
    which shows up as longer queues, and phase flipping is monitored by the XAI flip analysis.
    """
    queued = ts.get_total_queued()                                   # halted vehicles (speed < 0.1 m/s)
    wait = sum(ts.sumo.lane.getWaitingTime(l) for l in ts.lanes)     # seconds those vehicles have been stopped
    return -(queued + wait / 100.0) / 10.0
```

- `queued`: halting vehicles on the junction's 8 incoming lanes (a count). `wait`: SUMO's lane waiting time summed over those lanes, in seconds; a car's waiting time is how long it has stood since it last moved. The reward is computed after the 5 s step, so it measures the result of the action.

**Why this form.** The queue term is the core: by Little's law its sum over the episode is total vehicle-seconds of delay, our main KPI. The wait term adds **fairness**: a car stopped for 90 s counts more than a new arrival, so a small approach (say two left-turners) cannot be starved forever. **Why `/100`:** seconds grow much faster than counts (ten cars waiting 30 s give `wait = 300` but `queued = 10`), so 100 s of waiting is made worth one extra stopped car. **Why `/10`:** it keeps per-step rewards around order 1; with `gamma = 0.95` returns are about 20 times that, a range where Q-values and critic targets train stably without clipping. Hypothetical made-up example: 12 halted cars with 400 s of total waiting give `-(12 + 4) / 10 = -1.6`.

**The switching penalty, told honestly.** An earlier `local_reward` subtracted a penalty when `ts.time_since_last_phase_change < delta_time` ("the light just switched"). It could never fire: a switch sets the counter to 0, `update()` then adds 1 for each of the 5 simulated seconds, and the reward is computed only after the step, so the counter is always at least 5. We **removed** the dead code rather than keep a fake feature. Switching is now penalised only **implicitly**: each switch inserts 3 s of yellow in which no new car enters, so queues grow and the reward drops. Flipping is measured separately by `switches_per_hour` and the XAI flip analysis (Member 6).

#### The constructor, `traffic_env.py` lines 91-113

```python
    def __init__(self, scenario="peak", seed=0, comm=True, coop_reward=0.0, episode_seconds=3600,
                 delta_time=5, yellow_time=3, min_green=10, record_vehicles=False):
        self.scenario, self.seed, self.comm, self.coop = scenario, seed, comm, coop_reward
        self.T, self.record_vehicles = episode_seconds, record_vehicles
        self.work = Path(tempfile.mkdtemp(prefix="traffic_rl_"))
        self.tripinfo = self.work / "tripinfo.xml"
        route = write_routes("off_peak", 0, episode_seconds, self.work)
        self.sumo_env = sumo_rl.SumoEnvironment(
            net_file=NET_FILE, route_file=route, num_seconds=episode_seconds, single_agent=False,
            delta_time=delta_time, yellow_time=yellow_time, min_green=min_green, max_green=60,
            observation_class=LocalObservation, reward_fn=local_reward, sumo_warnings=False,
            add_system_info=False, add_per_agent_info=False,  # we compute cheaper per-lane KPIs in step()
            additional_sumo_cmd=f"--tripinfo-output {self.tripinfo} --tripinfo-output.write-unfinished "
                                f"--no-step-log",
            time_to_teleport=300,
        )
        self.sumo_env._meta = {}
        orig_step = self.sumo_env._sumo_step
        def sumo_step():  # SUMO-RL advances 1 s at a time; record a GUI frame every 2 simulated seconds
            orig_step()
            if self.record_vehicles and int(self.sumo_env.sim_step) % 2 == 0:
                self.frames.append(self.snapshot())
        self.sumo_env._sumo_step = sumo_step
```

- Timings default to `delta_time=5`, `yellow_time=3`, `min_green=10`. Training passes `episode_seconds=1800` (`main.py train --seconds` default); evaluation uses 3600. Each env gets a temp folder; the dummy `off_peak` route only satisfies SUMO-RL's constructor.
- **`single_agent=False`:** `SumoEnvironment` takes a dict of actions and returns dicts of observations and rewards keyed by light id, a parallel multi-agent API. We avoid SUMO-RL's PettingZoo wrapper because it breaks with pettingzoo 1.28: SUMO-RL calls `agent_selector(self.agents)` after `from pettingzoo.utils import agent_selector`, but in 1.28 that name is the **module** `pettingzoo.utils.agent_selector` (the class is now `AgentSelector`), so it fails with `TypeError: 'module' object is not callable`.
- `max_green=60` is passed, but SUMO-RL 1.4.5's docstring says it "is currently ignored": there is no forced maximum green.
- `observation_class` and `reward_fn` plug in our functions. `add_system_info=False, add_per_agent_info=False` disable SUMO-RL's per-vehicle info loops (see Performance).
- `--tripinfo-output.write-unfinished`: vehicles still in the network at the end also get a record. `--no-step-log` silences the console.
- `time_to_teleport=300`: a car stuck for 300 s is removed and re-inserted further along. SUMO-RL's default -1 (never) lets a gridlock freeze the episode, e.g. in `incident` or under the early random policy; 300 s is SUMO's own default.
- Lines 107-113 wrap the one-second step: with `record_vehicles` (website only), a `snapshot()` frame is stored every 2 simulated seconds.
- Lines 114-120 (not shown): 4 agent ids, `n_actions = 4`, and `feature_names`, the 14 local names plus `nbr_queue_N/S/E/W` when `comm=True`. `obs_dim` is 14 or 18.

#### Metadata and neighbours (lines 123-144) and phase names (146-158)

`_build_meta` runs once per simulation. For each incoming lane it finds the approach with `_approach_of` and asks TraCI for the junction at the start of the lane's edge (`edge.getFromJunction`); if that is another traffic light, it is the neighbour on that side (J1's south approach comes from J5, so `nbr["S"] = "5"`). It also stores `all_lanes` (all non-internal lanes) for network KPIs. `_phase_label` finds which approaches each green state serves and whether all its `G` links are left turns, producing the same four names from the network; they label phases in `snapshot()`, while `feature_names` hard-codes the order. `_augment` (lines 160-168, Member 4's part) appends each neighbour's mean queue (mean of features 6-9) per direction, 0 at the border.

#### Reset and `mixed` seeding, `traffic_env.py` lines 174-191

```python
    def reset(self, scenario=None, seed=None):
        self.scenario = scenario or self.scenario
        self.seed = self.seed if seed is None else seed
        sc = self.scenario
        if sc == "mixed":  # training curriculum: random scenario every episode
            sc = SCENARIOS[np.random.default_rng(self.seed).integers(len(SCENARIOS))]
        self.current_scenario = sc
        self.sumo_env._route = write_routes(sc, self.seed, self.T, self.work)
        self.sumo_env.close()
        raw = self.sumo_env.reset(seed=self.seed)
        self._build_meta()
        raw = self.sumo_env._compute_observations()  # recompute now that lane metadata exists
        self.t_decide, self.steps, self.switches = 0.0, 0, {a: 0 for a in self.agent_ids}
        self.queue_trace, self.wait_trace, self.reward_sum = [], [], 0.0
        self.last_phase = {a: 0 for a in self.agent_ids}
        self.frames, self._vid = [], {}
        self.obs = self._augment(raw)
        return self.obs
```

- With `mixed` (training), the scenario comes from a fresh NumPy generator seeded with the episode seed. Both trainers call `env.reset(seed=ep)` (seed 0, 1, 2, ...). **One seed controls everything:** the scenario, the surge timing and entries, and SUMO's `--seed` (Poisson draws, driver imperfection). Any episode can be replayed exactly; each scenario appears about a quarter of the time, not exactly balanced.
- Then a new route file is written, SUMO is restarted, metadata rebuilt, observations recomputed and counters cleared. (`t_decide` and `last_phase` are never used; harmless leftovers.)

#### Step and the switch counter, `traffic_env.py` lines 193-212

```python
    def step(self, actions):
        actions = {a: int(actions[a]) for a in self.agent_ids}
        for a, act in actions.items():
            ts = self.sumo_env.traffic_signals[a]
            if act != ts.green_phase and ts.time_since_last_phase_change >= ts.min_green + ts.yellow_time:
                self.switches[a] += 1
        raw, rew, dones, _ = self.sumo_env.step(actions)
        s = self.sumo_env.sumo
        n_veh = sum(s.lane.getLastStepVehicleNumber(l) for l in self.all_lanes)
        info = {"system_total_stopped": sum(s.lane.getLastStepHaltingNumber(l) for l in self.all_lanes),
                "system_mean_waiting_time": sum(s.lane.getWaitingTime(l) for l in self.all_lanes) / max(n_veh, 1)}
        self.reward_sum += sum(rew.values())  # local reward only, so episode reward is comparable across methods
        if self.coop > 0:
            rew = {a: rew[a] + self.coop * float(np.mean([rew[n] for n in self.neighbours(a)])) for a in self.agent_ids}
        self.obs = self._augment(raw)
        self.steps += 1
        self.queue_trace.append(info["system_total_stopped"])
        self.wait_trace.append(info["system_mean_waiting_time"])
        done = dones["__all__"]
        return self.obs, rew, done, info
```

- Lines 195-198 count a switch only if it really happens: a different phase **and** the 13 s condition. This mirrors SUMO-RL's `set_next_phase`, which **silently ignores** an early switch request. There is no action masking; `can_switch` tells the agent when a request will work.
- Inside SUMO-RL, keeping the phase extends the green by 5 s. An allowed switch shows 3 s of yellow, then 2 s of the new green. The next switch needs 13 s, and decisions come every 5 s, so the earliest is 15 s after the change: **every green lasts at least 12 s**.
- Lines 200-203 compute network KPIs with per-lane calls (total halted, mean current wait per vehicle).
- Line 204 sums the **local** rewards before any cooperative mixing, so cumulative reward means the same for every method. Lines 205-206 add `0.5 * mean(neighbour rewards)` when `coop_reward > 0` (MAPPO).
- `done` at the time limit is a **truncation**, not a terminal state; Member 2's DQN keeps bootstrapping there.

#### Snapshot (lines 214-230)

`snapshot()` returns, per light, phase index and name, yellow flag, signal state string and halting count per approach, and per vehicle `[stable id, x, y, heading, stopped?, is-incident?]`.

#### Episode metrics from tripinfo, `traffic_env.py` lines 232-249

```python
    def episode_metrics(self):
        """Close the simulation and compute episode KPIs from SUMO's tripinfo file."""
        self.sumo_env.close()
        trips = ET.parse(self.tripinfo).getroot().findall("tripinfo") if self.tripinfo.exists() else []
        trips = [t for t in trips if t.get("id") != "incident"]
        done = [t for t in trips if float(t.get("arrival", -1)) >= 0]
        def mean(key, rows):
            return float(np.mean([float(t.get(key)) for t in rows])) if rows else math.nan
        return {
            "scenario": self.current_scenario, "seed": self.seed,
            "avg_waiting_time": mean("waitingTime", trips),   # s per vehicle (incl. unfinished)
            "avg_travel_time": mean("duration", trips),       # s per vehicle
            "avg_time_loss": mean("timeLoss", trips),
            "throughput": len(done),                          # vehicles that left the network
            "avg_queue": float(np.mean(self.queue_trace)) if self.queue_trace else 0.0,
            "cumulative_reward": self.reward_sum,
            "switches_per_hour": float(np.mean(list(self.switches.values()))) * 3600.0 / self.T,
        }
```

- Closing SUMO finishes `tripinfo.xml`; the incident vehicle is dropped.
- **`write-unfinished`:** cars still in the network at the end get a record with `arrival="-1"`. They **are** in the waiting, travel-time and time-loss means (time so far) but **not** in `throughput` (`arrival >= 0` only). Without the flag, a controller that strands cars would look better, since only finished cars would be averaged (survivor bias).
- Limits: unfinished durations are truncated at the end (underestimates), and cars that never got into the network are, as far as we know, not written (SUMO has a separate option for undeparted vehicles).
- tripinfo `waitingTime` is total halting time over the whole trip; the reward uses the current stop duration. Related, not identical.
- `avg_queue` = mean per-step network halting count; `switches_per_hour` = mean real switches per light, scaled to one hour.

### Performance: per-lane aggregates instead of per-vehicle calls

Every TraCI call is a socket round trip, so the number of calls dominates run time. SUMO-RL's built-in info asks every vehicle for speed and waiting time, and its accumulated-waiting function makes several calls per car (`getLastStepVehicleIDs`, `getLaneID`, `getAccumulatedWaitingTime`), so calls grow with traffic. We switched those off and ask lane-level questions (`getLastStepVehicleNumber`, `getLastStepHaltingNumber`, `getWaitingTime`): a fixed number of calls per step. A random-policy episode dropped from **16.8 s to 6.1 s**, almost 3 times faster, so more training episodes fit in the same time.

### The website Overview page, `code/web/src/app/page.tsx`

The landing page shows a headline, buttons to Simulator and Results, an animated **replay** of the network, four headline numbers, per-scenario bars and cards to the other pages. It does not run SUMO. `page.tsx` lines 13-38:

```tsx
function HeroReplay() {
  const { meta } = useData();
  const [sim, setSim] = useState<SimResult | null>(null);
  const timeRef = useRef(0);
  useEffect(() => {
    fetch("/data/sims/MAPPO_peak.json")
      .then((r) => (r.ok ? r.json() : null))
      .then(setSim)
      .catch(() => setSim(null));
  }, []);
  useEffect(() => {
    if (!sim) return;
    const end = sim.frames.at(-1)?.t ?? 0;
    let raf = 0;
    let last = performance.now();
    const tick = (now: number) => {
      timeRef.current = (timeRef.current + ((now - last) / 1000) * 6) % end;
      last = now;
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [sim]);
  if (!meta || !sim) return <Skeleton className="aspect-square w-full" />;
  return <NetworkCanvas meta={meta} frames={sim.frames} timeRef={timeRef} label="MAPPO, morning peak, replay" />;
}
```

- It fetches the **pre-computed** `MAPPO_peak.json`, written by `python main.py export-web` (`server/export.py`: MAPPO, `peak`, 600 s, seed 3000, `record_vehicles=True`), so its frames are your `snapshot()` output. A skeleton shows while loading.
- The loop advances a time pointer at 6x real speed and wraps at the last frame; `NetworkCanvas` (Member 4) draws lanes from the network metadata (backend `/api/meta` if it is running, else static `meta.json`) and cars from the frames.
- The headline numbers are computed **in the browser** from the evaluation results (backend `/api/results`, else static `results.json`): best RL method by mean waiting time, its change versus Fixed-time and Actuated, and per-scenario improvement. Nothing is hard-coded; with no results the section is hidden.

## Design decisions and rejected alternatives

| Decision | Chosen | Rejected | Why |
|---|---|---|---|
| Simulator | SUMO 1.29 + SUMO-RL 1.4.5 | CityFlow, custom model | standard microscopic simulator; SUMO-RL handles yellow and min green safely |
| Connection | TraCI socket | libsumo | libsumo failed to install; we regained speed by cutting calls |
| API | `SumoEnvironment(single_agent=False)` | PettingZoo wrapper | wrapper crashes with pettingzoo 1.28; base class is already dict-in/dict-out |
| Agents | one per junction | one central agent | central agent: 256 joint actions, 56+ inputs growing with the network; local agents scale and match real deployments |
| State | 14 named per-approach features (+4) | per-lane default; image-like grid (DTSE) | small, normalised, human-readable for XAI; images need CNNs, more data, and cannot be explained by feature name |
| Action | choose any of 4 phases | keep/switch in a fixed cycle | can skip empty phases; still only 4 actions |
| Reward | `-(queue + wait/100)/10` | pressure; diff-waiting-time; throughput | linked to delay (Little's law), fair, explainable, cheap lane calls; diff-waiting-time is noisy and needs per-vehicle calls; pressure ignores waiting |
| Switch cost | implicit (3 s yellow) | explicit penalty | the explicit one was dead code; flipping is measured separately |
| Episodes | 1800 s train, 3600 s eval | equal length | twice the training episodes per hour; scenarios scale with T |
| Gridlock | `time_to_teleport=300` | never teleport | a frozen network wastes episodes |
| KPIs | tripinfo + `write-unfinished` | per-step averages | per-vehicle truth without survivor bias |

## How your part connects to the other members

- **Member 2 (IDQN):** trains on `TrafficEnv(scenario="mixed", comm=False)`, so the network input is 14 features. Uses your reward and your `done` (a time-limit truncation, so it keeps bootstrapping). Its Q-values scale with your reward scale.
- **Member 3 (MAPPO):** trains with `comm=True` and `coop_reward=0.5`, so the actor gets the 18 features plus a one-hot agent id, and the reward is mixed with neighbours. The centralised critic concatenates all four agents' observations (plus the id), so it relies on your fixed agent order (`agent_ids`).
- **Member 4 (communication and baselines):** `_augment` and the cooperative reward live inside your environment. The baselines use your `meta` (lanes per approach) and the same `TrafficSignal` rules, so Fixed-time and Actuated face the same yellow and minimum-green constraints as the RL agents. That makes the comparison fair. The live network canvas draws your `snapshot()` frames.
- **Member 5 (evaluation, backend, export):** calls `reset(scenario, seed)`, `step`, and `episode_metrics()` for every method, scenario and seed; uses `env.steps` for milliseconds per decision; and builds the website JSON from your `snapshot()` and `step` info.
- **Member 6 (XAI):** uses your `feature_names` as the names in SHAP plots and decision rules, relies on all features being in 0 to 1, and names actions with `PHASES` in `xai/explain.py`, which uses the same phase order as your environment.

## Results

Read the results as a check of the test bench: the scenarios should differ clearly in difficulty, and the reward should move together with waiting time and queue, showing that it measures what we care about.

{{file:code/results/results_snapshot.md}}

## Likely discussion questions with model answers

<div class="qa" markdown="1"><p class="q">(Rubric: at least two agents.) How many agents are there and where are they implemented?</p><div class="a" markdown="1">Four, one per signalised junction (ids 1, 2, 5, 6). `TrafficEnv` takes them from SUMO-RL's traffic signals (`self.agent_ids = list(self.sumo_env.ts_ids)`), and `reset` and `step` return one observation and one reward per agent. IDQN and MAPPO control these four agents.</div></div>

<div class="qa" markdown="1"><p class="q">(Rubric: roles and responsibilities.) What exactly is each agent responsible for?</p><div class="a" markdown="1">Each agent controls only its own junction. It observes its four approaches (queue and wait per side), its phase and timers, and optionally its neighbours' queues. Every 5 s it chooses the next green phase, and it is rewarded for keeping its own incoming lanes free of stopped and long-waiting cars; with MAPPO, partly also for its neighbours' state.</div></div>

<div class="qa" markdown="1"><p class="q">Write down the MDP. Is it really an MDP?</p><div class="a" markdown="1">S is the full SUMO state, A_i = {NS_through, NS_left, EW_through, EW_left}, P is SUMO advancing 5 s with random Poisson arrivals and driver noise, R_i = -(queued + wait/100)/10 on the agent's incoming lanes, gamma = 0.95. It is not a plain MDP: each agent sees only a 14 or 18 number observation, and four agents act at once. So it is a partially observable stochastic game, close to a cooperative Dec-POMDP.</div></div>

<div class="qa" markdown="1"><p class="q">What are SUMO and TraCI, and does the code use libsumo?</p><div class="a" markdown="1">SUMO is a microscopic traffic simulator: every car follows a car-following and lane-change model. TraCI is its control interface: Python sends commands over a socket and SUMO answers. Line 26 requests libsumo (in-process, faster), but libsumo failed to install, so traci falls back to the socket client. The "~2x" comment is a hoped-for gain, not a measurement. Side effect: SUMO-RL uses one default connection, so one simulation per process.</div></div>

<div class="qa" markdown="1"><p class="q">Why not use SUMO-RL's PettingZoo interface, which is the standard multi-agent API?</p><div class="a" markdown="1">It crashes with the installed pettingzoo 1.28. SUMO-RL imports `agent_selector` from `pettingzoo.utils` and calls it, but in 1.28 that name resolves to a module (the class was renamed `AgentSelector`), giving "TypeError: module object is not callable". `SumoEnvironment(single_agent=False)` already gives a parallel dictionary API, so we wrap it directly and avoid the extra layer.</div></div>

<div class="qa" markdown="1"><p class="q">List all observation features and how they are normalised.</p><div class="a" markdown="1">Phase one-hot (4, already 0/1); `can_switch` (1 if 13 s have passed since the last change); `elapsed_green` (seconds since last change / 60, clipped at 1); `queue_N/S/E/W` (mean over the approach's 2 lanes of halting cars / lane capacity, clipped at 1); `wait_N/S/E/W` (summed lane waiting time / number of cars on the approach / 120 s, clipped at 1). With communication, `nbr_queue_N/S/E/W` is the neighbour's mean queue feature, 0 at the border. All values lie in 0 to 1.</div></div>

<div class="qa" markdown="1"><p class="q">How exactly is the per-approach queue computed?</p><div class="a" markdown="1">SUMO-RL's `get_lanes_queue()` gives, for each incoming lane, halting vehicles (speed below 0.1 m/s) divided by the lane capacity in vehicles, `length / (2.5 + mean vehicle length)`, clipped at 1. `_approach_of` assigns each lane to N, S, E or W by comparing its start point with the junction position. The approach queue is the mean of its two lane values. So it is "how full of stopped cars the approach is", not a raw count.</div></div>

<div class="qa" markdown="1"><p class="q">Averaging the through lane and the left lane loses information. Is that a problem?</p><div class="a" markdown="1">Yes, it is a real limitation. Because the phases separate through and left movements, the agent would benefit from knowing whether the queue is in the left lane or the through lane. The wait feature helps a little, and the agent can learn from the effect of its actions, but splitting each approach into through and left queues (8 queue features) is one of the first improvements I would make.</div></div>

<div class="qa" markdown="1"><p class="q">Explain the phase timings: delta 5 s, yellow 3 s, min green 10 s.</p><div class="a" markdown="1">Agents decide every 5 s. A switch gives 3 s of yellow, then 2 s of the new green in that step. The next switch is accepted only after 13 s (10 green + 3 yellow); decisions come at 5, 10, 15 s, so the earliest is at 15 s and every green lasts at least 12 s. 5 s is short enough to react but long enough for an action to have an effect; 3 s yellow and 10 s minimum green are common safe values.</div></div>

<div class="qa" markdown="1"><p class="q">What happens if an agent asks to switch before the minimum green is over?</p><div class="a" markdown="1">SUMO-RL silently ignores it and keeps the green another 5 s; we do not mask actions. `can_switch` tells the agent when a switch will be accepted, and our switch counter uses the same 13 s rule. There is also no maximum green: `max_green=60` is passed but ignored by SUMO-RL 1.4.5, so nothing forces a light to release a blocked approach. In the surge runs that gridlocked, the agents switched far less often (145 to 172 switches/h against about 237 normally); the missing maximum green is a likely contributor, but that is an observation, not a proven cause.</div></div>

<div class="qa" markdown="1"><p class="q">Why does the reward have this form and scale?</p><div class="a" markdown="1">Summed over time, the queue term is total vehicle-seconds of delay (Little's law), our main KPI. The wait term prioritises cars that have waited long, so no approach is starved. Dividing seconds by 100 puts them on the scale of car counts; dividing by 10 keeps per-step rewards near order 1, so with gamma 0.95 returns and Q-values stay in a range networks learn well. It is negative because it is a cost; 0 means an empty junction.</div></div>

<div class="qa" markdown="1"><p class="q">Is there a penalty for switching phases?</p><div class="a" markdown="1">Not an explicit one. The first version had a penalty triggered by `time_since_last_phase_change < delta_time`, but it could never fire: a switch resets the counter to 0, the simulator then advances 5 one-second steps, and only then is the reward computed, so the counter is always at least 5. We removed the dead code. Switching is penalised implicitly, because every switch costs 3 s of yellow, which raises queues and waiting. Flipping is also tracked by `switches_per_hour` and the XAI flip analysis.</div></div>

<div class="qa" markdown="1"><p class="q">Why not use pressure as the reward?</p><div class="a" markdown="1">Pressure (outgoing minus incoming vehicles) has good throughput theory and is used in PressLight. But it ignores waiting time, so a small approach could be starved, and it depends on downstream counts the agent does not control. Our KPI is waiting time, so our reward is better aligned and easier to explain. Pressure would make a good ablation.</div></div>

<div class="qa" markdown="1"><p class="q">Why not an image-like state, like a grid of cells with car positions?</p><div class="a" markdown="1">It holds more information (for example approaching cars), but needs convolutional networks and far more samples, and its inputs are unnamed pixels. Our decisions must be explained with SHAP and decision trees, which need named features like `queue_N`. For four agents on a CPU, a small readable state was the better trade-off.</div></div>

<div class="qa" markdown="1"><p class="q">What does `period="exp(rate)"` mean, and why Poisson arrivals?</p><div class="a" markdown="1">SUMO draws the time between two cars of that flow from an exponential distribution with the given rate per second, which makes the arrivals a Poisson process. We split each entry's hourly rate into (entry, exit) flows with shares 0.6 straight and 0.4/6 for each of the 6 other exits; thinning keeps each part Poisson, and the entry total is still Poisson. Poisson is the standard model for independent random drivers and gives realistic bunching.</div></div>

<div class="qa" markdown="1"><p class="q">Describe the four scenarios and why each one is there.</p><div class="a" markdown="1">`off_peak`: 200 veh/h per entry, the easy case where adaptive control must not hurt. `peak`: NS rises from 300 to 650 for the middle half, then 350; unbalanced, changing demand. `surge`: base 300, two random entries +700 veh/h for a quarter of the episode; sudden events. `incident`: 380 veh/h plus a broken-down car blocking lane 0 of the J1 to J2 road for half the episode; capacity loss and spill-back.</div></div>

<div class="qa" markdown="1"><p class="q">Why is the incident a real vehicle and not just a reduced speed limit?</p><div class="a" markdown="1">A stopped vehicle with a scheduled `<stop>` produces the real effect: cars must change lanes around it, the lane's capacity really drops, and the queue can spill back into junction 1. A speed limit change would slow traffic but not block a lane. We exclude the vehicle with id `incident` from the KPIs, so it does not count as a waiting car.</div></div>

<div class="qa" markdown="1"><p class="q">How does the `mixed` training scenario work, and is it reproducible?</p><div class="a" markdown="1">The trainers call `env.reset(seed=ep)`. With `mixed`, the scenario is `SCENARIOS[np.random.default_rng(seed).integers(4)]`. The same seed also chooses the surge timing and entries and is passed to SUMO as `--seed`. So one number fixes the whole episode, and any episode can be replayed exactly. Over many episodes each scenario appears roughly a quarter of the time, so the agents learn one policy for all conditions.</div></div>

<div class="qa" markdown="1"><p class="q">Are the evaluation seeds really unseen during training?</p><div class="a" markdown="1">Yes. Training uses the episode number as seed (0 to 99 for IDQN, 0 to 299 for the MAPPO variants), and evaluation uses seeds 1000, 1001 and 1002, far outside that range. Evaluation also runs 3600 s on all four scenarios, while each training episode ran 1800 s on one scenario.</div></div>

<div class="qa" markdown="1"><p class="q">Why 1800 s training episodes but 3600 s evaluation episodes?</p><div class="a" markdown="1">Training time is limited by simulation speed, so 30-minute episodes give about twice as many episodes per hour of compute. Scenario windows are fractions of T, so a short episode still contains the whole rush, surge or incident. Evaluation uses a full hour for more stable statistics and to check that the policy, which has no clock input, works over a longer horizon than it was trained on.</div></div>

<div class="qa" markdown="1"><p class="q">What is `time_to_teleport=300` and does it distort the results?</p><div class="a" markdown="1">A vehicle that cannot move for 300 s is removed and re-inserted further along its route. This keeps a gridlock from freezing the simulation completely, which matters for the early random policy and the incident scenario. 300 s is SUMO's own default (SUMO-RL's -1 disables it). The rule is the same for all methods, but it only acts in jammed runs, so it may soften the worst cases, such as the surge gridlocks of MAPPO and MAPPO-noComm; we did not count teleports.</div></div>

<div class="qa" markdown="1"><p class="q">What does `write-unfinished` change in the metrics?</p><div class="a" markdown="1">SUMO normally writes a tripinfo record only when a car finishes. With `--tripinfo-output.write-unfinished`, cars still in the network at the end also get a record, with `arrival = -1`. We include them in the average waiting, travel time and time loss, but count only `arrival >= 0` as throughput. This removes survivor bias: a controller that leaves many cars stuck is penalised. Their durations are truncated at the end, so the averages are, if anything, slightly optimistic.</div></div>

<div class="qa" markdown="1"><p class="q">How did you speed up the environment?</p><div class="a" markdown="1">Every TraCI call is a socket round trip, and SUMO-RL's default info and waiting-time functions loop over every vehicle, so calls grow with traffic. We disabled them and ask per-lane aggregates (vehicle number, halting number, waiting time), a fixed number of calls per step. A random-policy episode dropped from 16.8 s to 6.1 s.</div></div>

<div class="qa" markdown="1"><p class="q">How does an agent know who its neighbours are?</p><div class="a" markdown="1">`_build_meta` looks at each incoming lane, asks TraCI for the junction at the start of that lane's edge (`getFromJunction`), and if that junction is another traffic light, stores it as the neighbour on that side. Nothing is hard-coded, so the same code would work on a bigger grid. `_augment` then appends each neighbour's mean queue as `nbr_queue_N/S/E/W`.</div></div>

<div class="qa" markdown="1"><p class="q">(Rubric: completion and functionality.) How do you know the environment is correct?</p><div class="a" markdown="1">`tests/test_smoke.py` checks that every scenario writes a valid route file and that only `incident` has the broken-down vehicle, and it runs full short episodes with Fixed-time, Actuated and MAPPO, asserting the observation shape, that all values are in 0 to 1, and that throughput is positive. The hard-coded phase order matches the net file's green states, and `_phase_label` derives the same names from the signal program. We also found and removed the dead switch penalty by reasoning through SUMO-RL's timer code.</div></div>

<div class="qa" markdown="1"><p class="q">(Rubric: GUI bonus.) What does the Overview page show, and is it a live simulation?</p><div class="a" markdown="1">It is not live. It loads a pre-computed replay, `/data/sims/MAPPO_peak.json`, made by `main.py export-web` from my environment's snapshots (MAPPO, peak scenario, 600 s, seed 3000), and animates it at 6x speed in a loop. Below it, four headline numbers and per-scenario bars are computed in the browser from the evaluation results (backend if running, else the exported `results.json`), so they always match the latest evaluation. Cards link to the Simulator, Results, Explainability and Team pages. The live simulation is on the Simulator page.</div></div>

<div class="qa" markdown="1"><p class="q">Why is the episode end treated as truncation, not termination?</p><div class="a" markdown="1">Traffic does not end at 1800 s; we just stop simulating. A true terminal state would mean "no future rewards", which is false here. So the learner should still bootstrap from the value of the last state, and Member 2's DQN does this. SUMO-RL's own code states that there are no terminal states and treats the time limit as truncation.</div></div>

<div class="qa" markdown="1"><p class="q">What would you improve in the environment if you had more time?</p><div class="a" markdown="1">Split each approach's queue into through and left lanes; add approaching-vehicle counts; mask invalid switches instead of ignoring them; enforce a real maximum green; add a pressure-reward ablation; test a larger grid or an OpenStreetMap network; and get libsumo working for speed.</div></div>

<div class="pagebreak"></div>

## Cheat sheet

<div class="box key" markdown="1">
**Network:** SUMO-RL's 2x2 grid (byte-identical), junctions 1, 2, 5, 6, 150 m apart, 2 lanes per road (lane 0 straight+right, lane 1 left only), 13.89 m/s. Neighbours: 1: S=5, E=2. 2: S=6, W=1. 5: N=1, E=6. 6: N=2, W=5.

**Phases (green index):** 0 `NS_through`, 1 `NS_left`, 2 `EW_through`, 3 `EW_left`. Net-file durations are never used.

**Timing:** decision every 5 s, yellow 3 s, min green 10 s, switch allowed after 13 s, so first possible switch 15 s after a change (green at least 12 s). `max_green=60` is ignored by SUMO-RL. Early switch requests are silently ignored (no masking).
</div>

<div class="grid2" markdown="1">
<div class="box" markdown="1">
**Observation (14 + 4):**

- phase one-hot (4)
- `can_switch` (13 s passed)
- `elapsed_green` = t / 60, clip 1 (includes yellow)
- `queue_N/S/E/W` = mean over 2 lanes of halting / capacity
- `wait_N/S/E/W` = lane waiting sum / cars / 120, clip 1
- comm: `nbr_queue_N/S/E/W` = neighbour's mean queue, 0 at border
</div>
<div class="box" markdown="1">
**Reward:** `r = -(queued + wait/100) / 10` on own 8 incoming lanes.

- queue term = delay (Little's law)
- wait term = fairness
- /100 balances terms, /10 keeps order 1
- no explicit switch penalty: old one was dead code (counter >= 5 at reward time); yellow is the implicit cost
- MAPPO: `r_i + 0.5 * mean(r_nbrs)`; KPI uses local only
</div>
</div>

<div class="grid2" markdown="1">
<div class="box" markdown="1">
**Scenarios** (rates veh/h per entry, windows as fractions of T):

- `off_peak` 200
- `peak` 300 / NS 650 middle half / NS 350
- `surge` 300, two random entries +700 for 0.25T, start in [0.2T, 0.5T]
- `incident` 380 + stopped car on `-h12_0` from 0.25T for 0.5T
- Poisson: `period="exp(per_sec)"`, 60 % straight, 0.4/6 each other exit
</div>
<div class="box" markdown="1">
**Episodes and seeds:**

- train 1800 s, `mixed`: scenario = `default_rng(seed).integers(4)`, `reset(seed=ep)`
- one seed drives scenario, surge RNG and SUMO `--seed`
- eval 3600 s, seeds 1000-1002 (disjoint from all training seeds)
- `time_to_teleport=300` (SUMO default; SUMO-RL default is off)
- done = time-limit truncation, gamma 0.95, horizon about 20 steps = 100 s
</div>
</div>

<div class="box" markdown="1">
**KPIs (tripinfo, `write-unfinished`):** avg waiting / travel time / time loss over all trips incl. unfinished (`arrival=-1`); throughput = finished only; incident car excluded; avg queue = mean network halting per step; cumulative reward = sum of local rewards; switches per hour per light.

**Plumbing:** TraCI over socket (libsumo missing, line 26 falls back; one sim per process). `SumoEnvironment(single_agent=False)` because the PettingZoo wrapper calls a module (`agent_selector`) in pettingzoo 1.28. Per-lane aggregates: random episode 16.8 s to 6.1 s.

**Formal model:** partially observable stochastic game, close to a cooperative Dec-POMDP; non-stationary for each agent.

**Overview page:** replays pre-computed `MAPPO_peak.json` (export-web, 600 s, seed 3000) at 6x; headline numbers computed in the browser from evaluation results (`/api/results` or static `results.json`).
</div>
