<div class="cover">
<div class="kicker">Study guide, Member 4</div>
<h1>Multi-Agent Coordination, Baselines and the Simulator</h1>
<p class="sub">How the four traffic-light agents talk and cooperate, the two classical controllers we compare against, and the website foundation with the live Simulator page.</p>
<div class="meta">Mariam Mohamed Ali El-Naqeeb</div>
</div>

<div class="pagebreak"></div>

## Your part in one paragraph

You own the part of the system that turns four separate traffic-light agents into a team. In the environment you wrote the neighbour discovery (`_build_meta`), the communication features (`_augment` adds four `nbr_queue` numbers, so the observation grows from 14 to 18), the `neighbours()` helper and the cooperative reward in `step()`, which adds half of the neighbours' mean reward to each agent's own reward when MAPPO is trained. You also designed the MAPPO-noComm ablation that tests whether this helps. Second, you wrote the Fixed-time and Actuated baselines, including an honest lane-mapping bug. Third, you built the website foundation and the Simulator page with its canvas renderer, fed by the FastAPI backend or by pre-computed JSON.

<div class="box key" markdown="1">

**What you must be able to do in the discussion**

- Draw the 2 x 2 grid and say, for each junction, which two of its four `nbr_queue` features are non-zero and why.
- Explain the four interaction types in the project: independent (IDQN), communicative (neighbour queue message), cooperative (mixed reward) and centralised critic (MAPPO training only).
- Define a Markov game and a Dec-POMDP, and explain non-stationarity and credit assignment in our setting.
- Say exactly what MAPPO-noComm removes (both the 4 features and the cooperative reward) and what it keeps (the centralised critic).
- Walk through `Actuated.act()` line by line: minimum green, gap-out, maximum green 40/15, phase skipping.
- Tell the lane-mapping bug story with the sanity-check numbers, and say why actuated control can lose to fixed-time at peak.
- Explain how the Simulator gets its data (live `POST /api/simulate` or static replay) and how the canvas draws signals and vehicles.
- Name the accessibility and design choices: dark mode, reduced motion, keyboard dropdown, responsive grid.

</div>

{{file:docs/src/_system_overview.md}}

## Theory you need

### Multi-agent systems in our project

A **multi-agent system** is a set of autonomous decision makers sharing one environment, where the outcome depends on what all of them do together. We have **four agents**, one per signalised junction (J1, J2, J5, J6). Each has the same **role**: choose which of the four green phases its junction serves next, every 5 seconds. The roles are symmetric, but the situations differ, because each junction sits in a different corner of the grid.

**Markov game.** The formal model for several agents acting at once: agents i = 1..n, a global state s, an action set A_i per agent, a transition function P(s' | s, a_1, ..., a_n) and a reward r_i(s, a_1, ..., a_n) per agent. Unlike a single-agent MDP, the next state depends on the **joint action**.

**Dec-POMDP.** A decentralised partially observable MDP: partial observations o_i and one shared team reward. Our agents are partially observable but have individual, neighbour-coupled rewards, so we are between independent agents and a pure Dec-POMDP team.

**Non-stationarity.** For one agent the others are part of the environment; while they learn, its transition probabilities keep changing, so the single-agent Markov assumption breaks.

**Credit assignment.** Deciding which agent caused a change in a shared outcome. A global reward hides it; a purely local reward ignores side effects on neighbours.

**Interaction types in our project.**

| Type | Where | What is shared | Phase |
|---|---|---|---|
| Independent | IDQN | nothing, 14 local features only | training and execution |
| Communicative | MAPPO | neighbour queue, 4 extra features | training and execution |
| Cooperative | MAPPO | 0.5 x neighbours' mean reward | training only (reward) |
| Centralised critic | MAPPO (Member 3's code) | critic sees all 4 observations | training only |

The centralised critic follows "centralised training, decentralised execution" (CTDE). In training the critic V(s, id_i) sees all four observations concatenated; at execution only the actor runs, and each junction needs only its own 18 numbers. The agents also share one actor network (parameter sharing with a one-hot agent id), so experience from one junction shapes the policy at all of them.

**Emergent coordination and the "green wave".** Consecutive junctions turning green in sequence so a platoon passes without stopping; engineers build it with signal offsets. We programmed none, but the design makes coordination learnable (details in the questions). It is something to look for in replays, not a guarantee.

**Scaling.** Neighbours-only messages stay at 4 numbers per agent for any city size; full broadcast grows with the number of agents (see the questions).

### Traffic-engineering basics for the baselines

- **Phase:** a set of movements that get green together. We have four: NS through (with right turns), NS left, EW through, EW left.
- **Cycle:** one pass through all phases. Cycle length C is the time from the start of one phase to the next start of the same phase.
- **Green split:** how the usable green time of a cycle is divided among phases.
- **Lost time:** time in each phase change where nobody effectively moves (our 3 s yellow, plus start-up delay).
- **Minimum green:** the shortest green allowed for safety (10 s in our environment).
- **Maximum green:** the cap that stops one phase from starving the others (our actuated controller: 40 s through, 15 s left).
- **Gap-out:** in actuated control, a phase ends early when no more vehicles are arriving. Real controllers detect a time gap between cars at a loop detector. Our version uses the simplest equivalent: the phase gaps out when there are zero halting vehicles left on the lanes it serves.
- **Webster's fixed-time plan:** for a pre-timed plan Webster's formula gives the delay-minimising cycle: C0 = (1.5 x L + 5) / (1 - Y), where L is the total lost time per cycle in seconds and Y is the sum over phases of the critical flow ratio y = flow / saturation flow. Green time is then split in proportion to y: g_i = (C0 - L) x y_i / Y. Our Fixed-time baseline is not Webster-optimised. It uses a hand-chosen 30/10/30/10 split that roughly matches our demand (60 percent of cars go straight, so through phases nominally get three times the green of left phases).

## Code deep dive

### Area A: Multi-agent coordination

#### Neighbour discovery, `code/traffic_rl/env/traffic_env.py`, lines 123-139

```python
def _build_meta(self):
    """Lanes per approach and neighbour per direction for every traffic light (done once per sim)."""
    s = self.sumo_env.sumo
    ids = set(self.agent_ids)
    meta = {}
    for tid, ts in self.sumo_env.traffic_signals.items():
        lanes = {d: [] for d in DIRS}
        nbr = {d: None for d in DIRS}
        for lane in ts.lanes:
            d = _approach_of(s, lane, tid)
            lanes[d].append(lane)
            upstream = s.edge.getFromJunction(s.lane.getEdgeID(lane)) if hasattr(s.edge, "getFromJunction") else None
            if upstream in ids:
                nbr[d] = upstream
        meta[tid] = {"lanes": lanes, "nbr": nbr}
    self.sumo_env._meta = meta
    self.meta = meta
```

- It runs once per simulation, right after `reset()`, because lane IDs and geometry only exist once SUMO is running.
- `ids` is the set of traffic-light IDs; in our network a light has the same ID as its junction, which makes the comparison below work.
- For each light we build two dictionaries keyed by N, S, E, W: incoming lanes from that side, and the neighbour on that side (initially `None`).
- `_approach_of` finds the side of a lane from geometry: the first point of the lane compared with the junction position.
- `getEdgeID` gives the road of the lane and `getFromJunction` the junction where that road starts, the upstream junction. The `hasattr` check guards against a SUMO binding without that call.
- If the upstream junction is an agent, it becomes the neighbour in that direction; a road from the map border leaves `None`.
- Result: J1 has `nbr = {N: None, S: "5", E: "2", W: None}` (IDs are strings). Every junction has two real neighbours, so two of its four message features are always zero. Nothing is hard-coded.

#### The message, `traffic_env.py`, lines 160-171

```python
def _augment(self, raw):
    if not self.comm:
        return {a: raw[a] for a in self.agent_ids}
    totals = {a: float(np.mean(raw[a][6:10])) for a in self.agent_ids}  # mean queue of the intersection
    out = {}
    for a in self.agent_ids:
        nb = [totals[self.meta[a]["nbr"][d]] if self.meta[a]["nbr"][d] else 0.0 for d in DIRS]
        out[a] = np.concatenate([raw[a], np.array(nb, dtype=np.float32)])
    return out

def neighbours(self, a):
    return [n for n in self.meta[a]["nbr"].values() if n]
```

- With `comm=False` the 14 local features are returned unchanged (IDQN and MAPPO-noComm in training).
- Indexes 6 to 9 are `queue_N..queue_W`, each normalised to 0..1 (halting vehicles over lane capacity). A junction's "message" is the **mean of its four approach queues**: one number saying how congested it is.
- Per direction, the feature is the neighbour's message, or 0.0 if there is none. Appending four numbers gives 18 features, `nbr_queue_N/S/E/W`.
- The agents do not send anything themselves: the environment computes the message from the neighbour's observation at the same step. In a real deployment it would be one number on a link between adjacent controllers.
- `neighbours(a)` returns the real neighbour IDs (two on our grid) for the cooperative reward.

#### Cooperative reward, `traffic_env.py`, lines 204-206

```python
self.reward_sum += sum(rew.values())  # local reward only, so episode reward is comparable across methods
if self.coop > 0:
    rew = {a: rew[a] + self.coop * float(np.mean([rew[n] for n in self.neighbours(a)])) for a in self.agent_ids}
```

- `rew` holds each agent's local reward from SUMO-RL: -(queued + wait/100)/10 on its own incoming lanes.
- `reward_sum` is accumulated **before** mixing, so cumulative reward stays comparable across all methods.
- If `coop > 0`, each reward becomes r_i + coop x mean(r_j over neighbours), computed from the old local rewards, so there is no double counting.
- The weight is set in `code/main.py` line 44: `coop_reward=0.5 if comm else 0.0`. Evaluation and the web backend use the default coop 0, which is fine, because the mixed reward only matters for learning.

#### The ablation wiring, `code/main.py` lines 43-44 and `code/traffic_rl/evaluation/evaluate.py` lines 54-57

```python
comm = not args.no_comm
env = TrafficEnv(scenario="mixed", comm=comm, coop_reward=0.5 if comm else 0.0, episode_seconds=args.seconds)
...
if name == "MAPPO-noComm":
    c = MAPPO(ids, N_LOCAL, A).load(MODELS / "mappo_nocomm.pt")
    c.name = name
    return LocalView(c)
```

- `--no-comm` switches off both the neighbour features and the cooperative reward; PPO settings, centralised critic and training scenarios stay the same.
- At evaluation all methods share one `comm=True` environment, and `LocalView` cuts observations to the first 14 numbers (`N_LOCAL = 14`) for controllers trained without communication.
- So the ablation asks: does the **neighbour interaction package** (message plus cooperative reward) help MAPPO? It does not separate the two. If asked, name the missing runs: comm without coop, and coop without comm.

### Area B: The two baselines, `code/traffic_rl/agents/baselines.py`

#### Phase-to-lane mapping, line 14

```python
PHASE_SERVES = {0: ("NS", 0), 1: ("NS", 1), 2: ("EW", 0), 3: ("EW", 1)}  # lane 0 = right+through, lane 1 = left only
```

Each phase index maps to the approaches it serves and the lane index of that movement on every approach. Phase 0 (NS through) serves lane 0 of the N and S approaches, phase 1 (NS left) serves lane 1 of N and S, and the same for EW. SUMO names lanes `edgeID_0`, `edgeID_1`, where lane 0 is the outer (right) lane.

#### FixedTime, lines 20-37

```python
def __init__(self, env, greens=(30, 10, 30, 10)):
    self.env, self.greens = env, greens
    self.reset()

def reset(self):
    self.phase = {a: 0 for a in self.env.agent_ids}
    self.timer = {a: 0 for a in self.env.agent_ids}

def act(self, obs):
    dt = self.env.sumo_env.delta_time
    out = {}
    for a in self.env.agent_ids:
        self.timer[a] += dt
        if self.timer[a] >= self.greens[self.phase[a]] + self.env.sumo_env.yellow_time:
            self.phase[a] = (self.phase[a] + 1) % 4
            self.timer[a] = 0
        out[a] = self.phase[a]
    return out
```

- Nominal greens: 30, 10, 30, 10 s. `act` runs once per decision (every 5 s); the timer grows by 5 and the phase advances when it reaches green plus the 3 s yellow.
- In 5 s steps the thresholds 33 and 13 s are reached at 35 and 15 s, so a through phase occupies 35 s and a left phase 15 s including yellow (real greens about 32 s and 12 s): a cycle of about 100 s.
- It ignores `obs`. All junctions start in phase 0 together, with no offsets.
- Same `act(obs) -> {agent: action}` interface as the RL agents, so evaluation and the website treat it like any controller.

#### Actuated, lines 49-71

```python
def _demand(self, a, phase):
    """Halting vehicles that phase `phase` would serve at intersection a."""
    s, meta = self.env.sumo_env.sumo, self.env.meta[a]["lanes"]
    axis, lane_idx = PHASE_SERVES[phase]
    lanes = [l for d in axis for l in meta[d] if l.endswith(f"_{lane_idx}")]
    return sum(s.lane.getLastStepHaltingNumber(l) for l in lanes)

def act(self, obs):
    out = {}
    for a in self.env.agent_ids:
        ts = self.env.sumo_env.traffic_signals[a]
        cur, elapsed = ts.green_phase, ts.time_since_last_phase_change - ts.yellow_time
        if elapsed < ts.min_green or (self._demand(a, cur) > 0 and elapsed < self.max_green[cur]):
            out[a] = cur  # keep green: minimum green not over, or vehicles still discharging
            continue
        nxt = cur
        for k in range(1, 4):  # next phase in cycle order that has demand
            cand = (cur + k) % 4
            if self._demand(a, cand) > 0:
                nxt = cand
                break
        out[a] = nxt
    return out
```

- `_demand` uses `PHASE_SERVES` to pick the served lanes: for each side of the axis it keeps lanes whose ID ends in `_0` or `_1` and sums SUMO's halting count (speed below 0.1 m/s). It reuses the lane lists from `_build_meta`.
- `elapsed` is the current green time: time since the last change minus the yellow.
- **Keep green** if the 10 s minimum green is not over, or if vehicles still halt on the served lanes and max green (`(40, 15, 40, 15)`) is not reached.
- **Gap-out:** once the served lanes have no halting vehicles, the keep condition fails and the phase can end early. **Max-out:** if the queue never clears, the phase ends at 40 s or 15 s.
- **Phase skipping:** the loop takes the first of the next three phases that has demand, so empty phases are skipped.
- Edge case: if no other phase has demand, `nxt` stays `cur`, even past max green, because there is nobody to switch to.

#### The bug story (tell this honestly)

Our first Actuated controller did worse than Fixed-time, which made no sense for light traffic. The cause was the lane mapping in `PHASE_SERVES`: it measured demand on the wrong lane index. In our network lane 0 carries through and right-turning cars and lane 1 is left-turn only, so the controller was extending phases for cars that phase does not serve and skipping phases that had queues. We fixed the mapping and ran an early sanity check during development (seed 100, 1800 s; these numbers are not in the final results files):

| Scenario | Actuated avg wait | Fixed-time avg wait |
|---|---|---|
| off_peak | 22.9 s | 36.4 s |
| peak | 54.7 s | 46.9 s |

The final evaluation shows the same pattern: off_peak 23.5 s against 38.2 s, peak 61.2 s against 53.2 s, and also worse in incident (48.9 s against 41.5 s). In light traffic Actuated is clearly better: it gaps out early and skips empty phases. At peak it is worse. We did not measure why, so present it as a hypothesis: `_demand` counts only halted vehicles, so a platoon that is still moving reads as zero demand and a green can end right after the 10 s minimum, while a busy cross street pulls the light away. That means more short greens and more 3 s yellows than the fixed plan's long greens of about 32 s. The lesson: **actuated control is not always better**, which is why we want learning agents that adapt to the demand level.

### Area C: The website foundation and the Simulator page

The website lives in `code/web` and uses Next.js 16 with the App Router, React 19, Tailwind CSS v4, Motion for animation, Recharts for charts, Phosphor icons and next-themes for light/dark mode.

**Foundation files.**

- `src/app/layout.tsx`: root layout with Geist fonts, metadata, a light/dark `themeColor`, `<Providers>`, the sticky `<Nav />`, `<main>` and footer. `suppressHydrationWarning` is on `<html>` because next-themes sets the `dark` class before hydration.
- `src/app/globals.css`: design tokens. `:root` holds the light palette (zinc neutrals, one amber accent, road, signal and per-method colours); `.dark` (line 31) overrides them; `@custom-variant dark` (line 3) ties Tailwind's `dark:` to that class; `@theme inline` (line 48) exposes the variables as classes like `bg-surface`; line 81 is a `prefers-reduced-motion` rule that shortens CSS animations and transitions.
- `src/components/providers.tsx`: `ThemeProvider` (class-based, default "system") around a `DataProvider` that loads metadata and results once and shares `live` through `useData()`.
- `src/components/ui.tsx`: shared pieces with one shape system (panels 16 px, controls 10 px): `Panel`, `Button` with focus outline, `Field`, `Segmented`, `Stat` with `CountUp`, `Skeleton`, `EmptyState`, `Reveal`, `Stagger`.
- `src/components/nav.tsx`: five page links with an animated active pill, a "Live SUMO" / "Offline replay" badge, the theme toggle and a mobile menu with `aria-expanded`.

#### Live backend or offline replay, `code/web/src/lib/api.ts`, lines 9-16 and 39-48

```ts
export function backendAvailable(): Promise<boolean> {
  if (!backendPromise) {
    backendPromise = fetch(`${API}/api/health`, { signal: AbortSignal.timeout(1500) })
      .then((r) => r.ok)
      .catch(() => false);
  }
  return backendPromise;
}
...
export async function runSimulation(p: SimParams, live: boolean): Promise<SimResult> {
  if (live) {
    return getJSON(`${API}/api/simulate`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...p, explain: true }),
    });
  }
  return getJSON(`/data/sims/${encodeURIComponent(p.method)}_${p.scenario}.json`);
}
```

- The health check runs once and its promise is cached; it gives up after 1.5 s, so an offline site never hangs.
- Live, the Simulator posts method, scenario, seed, duration and `explain: true` to `/api/simulate`.
- Offline, it reads `public/data/sims/<method>_<scenario>.json` from `python main.py export-web`, which runs MAPPO, IDQN, Actuated and Fixed-time on every scenario (seed 3000, 600 s). MAPPO-noComm is not exported, so for missing combinations the page shows a "not pre-computed" message, and seed and duration are disabled.

#### The backend side, `code/traffic_rl/server/api.py`, lines 183-188 and 96-120

`api_simulate` rejects unknown methods or scenarios with HTTP 400 and calls `simulate()` inside a lock, because one SUMO process is shared; `SimRequest` limits seed to 0..10000 and duration to 120..3600 s. `simulate()` loops `ctrl.act(obs)` then `env.step(actions)` and stores, per agent and decision, the time, action, phase before, observation and, for RL methods, the action scores. When an RL agent switches phase it attaches Member 6's explanation. It returns `frames` (a snapshot every 2 simulated seconds), `decisions`, a halted-vehicle `series` and the episode KPIs.

#### The Simulator page, `code/web/src/app/simulator/page.tsx`, lines 37-54 and 62-84

```tsx
const run = useCallback(async () => {
  setLoading(true);
  setError(null);
  setPlaying(false);
  try {
    const methods = compareWith === "none" ? [method] : [method, compareWith];
    const out = [];
    for (const m of methods) out.push(await runSimulation({ method: m, scenario, seed, seconds }, live));
    setRuns(out);
    timeRef.current = 0;
    setT(0);
    setPlaying(true);
  } catch (e) {
    setError(live ? String(e) : "This combination was not pre-computed. Start the Python backend to run any configuration live.");
  } finally {
    setLoading(false);
  }
}, [method, compareWith, scenario, seed, seconds, live]);
...
useEffect(() => {
  if (!playing) return;
  let raf = 0;
  let last = performance.now();
  let lastUi = 0;
  const tick = (now: number) => {
    const dt = (now - last) / 1000;
    last = now;
    timeRef.current = Math.min(timeRef.current + dt * Number(speed), duration);
    if (now - lastUi > 120) {
      setT(timeRef.current);
      lastUi = now;
    }
    if (timeRef.current >= duration) {
      setPlaying(false);
      setT(duration);
      return;
    }
    raf = requestAnimationFrame(tick);
  };
  raf = requestAnimationFrame(tick);
  return () => cancelAnimationFrame(raf);
}, [playing, speed, duration]);
```

- **Compare mode:** with a second method, both runs are fetched one after the other (the backend runs one SUMO at a time anyway) and play side by side on the same clock. Then the clock resets and playback starts; errors go to a banner.
- **Playback:** simulation time lives in `timeRef`, a ref, not state. Each animation frame advances it by elapsed real time times the speed (1, 5, 10 or 25x). State `t` updates only about every 120 ms for the slider, clock, panel and chart marker, while the canvas reads the ref directly, so cars move at full frame rate without re-rendering React every frame.
- The page also has the controls panel, play/pause, restart, time slider, legend, and a Recharts chart of halted vehicles with a marker that follows playback.
- **Intersection panel** (lines 251-357): for the selected junction (click the map or use the J1/J2/J5/J6 switcher) it shows the current phase, phase changes so far, halted vehicles per approach, and for RL methods one bar per phase: **policy probability** for MAPPO, **Q-value** for IDQN (min-max scaled). "Why the last phase change?" shows the latest explained switch: text, SHAP bars and a what-if counterfactual; for baselines it states the rule. In compare mode this panel describes the first run, and the KPI panel shows its percentage change against the second.

#### The canvas renderer, `code/web/src/components/network-canvas.tsx`, lines 150-189 (abridged)

```tsx
// signal heads at the stop line of every controlled lane
for (const l of meta.lanes) {
  const link = laneLinks.get(l.id);
  if (!link) continue;
  const ch = f0.lights[link.tls]?.state[link.idx] ?? "r";
  const color = ch === "G" || ch === "g" ? colors.g : ch === "y" || ch === "Y" ? colors.y : colors.r;
  ...
}
// vehicles, interpolated between the two closest frames
const next = new Map(f1.vehicles.map((v) => [v[0], v]));
for (const v of f0.vehicles) {
  const n = next.get(v[0]);
  let x = v[1], y = v[2], a = v[3];
  if (n) {
    x += (n[1] - x) * k;
    y += (n[2] - y) * k;
    a = lerpAngle(a, n[3], k);
  } else if (k > 0.5) continue; // vehicle left the network
  ...
  ctx.fillStyle = v[5] ? colors.r : v[4] ? colors.accent : colors.car;
```

- **Signals from the SUMO state string.** SUMO describes a light as a string like `GGrrrrGGrrrr`, one letter per controlled link. `laneLinks` maps each incoming lane to its light and link index; the canvas reads that character and draws a bar across the stop line: G or g green, y or Y amber, else red.
- **Finding the frame.** `frameIndex` (lines 26-35) binary-searches the last frame at or before the playback time; `k` is the fraction of the way to the next frame.
- **Interpolation.** Stable vehicle IDs let a car be matched between f0 and f1. Position moves linearly and heading uses `lerpAngle`, the short way round 360 degrees. A car missing from the next frame vanishes halfway.
- **Colours.** Incident car red, stopped car amber, moving car light. Colours come from CSS variables and the effect re-runs on theme change, so the canvas follows dark mode.
- **Sizing and selection.** A `ResizeObserver` rescales to the container (device pixel ratio capped at 2); `py` flips SUMO's upward y axis. A click selects the nearest junction and draws an accent ring.

#### Accessible dropdown, `code/web/src/components/select.tsx`, lines 70-88

`Select` is a button with `aria-haspopup="listbox"`, `aria-expanded` and `aria-controls`, plus a `role="listbox"` popover with `aria-activedescendant` and `role="option"` items. `onKey` opens it with arrows, Enter or Space, moves with Up, Down, Home, End, picks with Enter or Space, and closes with Escape or Tab. `useReducedMotion()` removes its entrance animation.

**Responsive design, dark mode, reduced motion, keyboard.** The page is one column on phones and canvas plus a 380 px side panel at `lg` (line 154); the controls go from 2 to 3 to 6 columns. Dark mode uses next-themes (system default plus a toggle), and canvas and charts read the same tokens. Reduced motion is honoured by the CSS rule and by `useReducedMotion` in the dropdown, page transitions and count-up numbers; the traffic playback still runs, because it is the content, and the user controls it with pause and speed. Every control is keyboard-reachable: real buttons with focus outlines, the dropdown, a labelled slider, and the junction switcher as the alternative to clicking the canvas (which is mouse-only, with `role="img"` and a label).

## Design decisions and rejected alternatives

| Decision | Rejected alternative | Why |
|---|---|---|
| One congestion number per neighbour | Full-state sharing (all 4 x 14 features to everyone) | Grows with the number of agents and is mostly irrelevant. The full state is used where it is cheap: in the centralised critic, at training time only. |
| Fixed, hand-designed message | Learned communication (CommNet, TarMAC style) | More parameters, harder to train on our budget, and the message would be an unreadable vector. A queue number is explainable with SHAP. |
| Neighbours from the road graph | Hard-coded neighbour table | `getFromJunction` works for any grid. |
| Cooperative weight 0.5 | Fully shared global reward | A global reward blurs credit assignment; 0.5 keeps the own junction dominant but prices in spill-back. |
| One joint ablation | Two separate ablations | One extra training run instead of two; the limit is that we cannot tell which part helps more. |
| Fixed-time and Actuated | Max-pressure baseline | Max-pressure (serve the largest upstream minus downstream queue) is a strong research baseline, but fixed-time and actuated are what cities run. Good future work. |
| Queue-based gap-out | Detector headway gap-out | Halting counts per lane already exist; emulating loop detectors adds code, not ideas. |
| Canvas for the network | SVG or DOM node per vehicle | Hundreds of cars at 60 frames per second means hundreds of DOM updates per frame plus React reconciliation. The canvas draws pixels in one loop from a ref. SVG and DOM stay for charts and controls. |
| Static JSON fallback | Backend required | The site must work on any laptop in the exam room, without SUMO or Python. |

## Connections to neighbouring members

- **Member 1 (environment).** You built inside their `TrafficEnv` and depend on their observation layout (queues at indexes 6-9), `_approach_of` and the local reward. Your `_build_meta` lane lists also feed the Actuated controller and the website's queues.
- **Member 3 (MAPPO).** They consume your 18 features and the 0.5 cooperative reward. The centralised critic is theirs, but its interaction role is part of your story.
- **Member 2 (IDQN).** IDQN is your "independent" interaction case: trained with `comm=False`, run through `LocalView` with 14 features.
- **Member 5 (evaluation, backend).** Their `load_controller` loads your baselines; their `simulate()` and `export_all()` produce the JSON (frames, decisions, series, metrics) your page plays back.
- **Member 6 (XAI).** The "why did it switch" panel shows their explanation objects; SHAP values for the `nbr_queue` features are the direct evidence of whether agents use your message.

## Results

Read the communication ablation as a controlled comparison: MAPPO and MAPPO-noComm share the same algorithm, critic and training budget, so a difference between them tests the effect of the neighbour interaction (message plus cooperative reward together). We expected the gap in spill-back scenarios such as incident and peak, but there the two are within about 1 s (incident: noComm 31.5 s, MAPPO 32.7 s). The only large gap is surge, where MAPPO gridlocked on one seed and noComm on two; with 3 seeds that is a hint, not a proof. Read the baselines as the floor every learner must clear: Fixed-time is the "do nothing clever" reference, and Actuated shows how much a simple rule can already gain, remembering from our sanity check that it can lose to Fixed-time at peak.

{{file:code/results/results_snapshot.md}}

## Discussion questions with model answers

<div class="qa" markdown="1"><p class="q">[At least two agents] How many agents does the system have, and where are they implemented?</p><div class="a" markdown="1">Four, one per signalised junction: J1, J2, J5 and J6. They are created in `TrafficEnv`, whose `agent_ids` come from SUMO-RL's traffic-signal list. Each agent gets its own observation, chooses its own action every 5 seconds and receives its own reward. On top of that we have several controller types that drive these four agents: IDQN, MAPPO, MAPPO-noComm and the two baselines.</div></div>

<div class="qa" markdown="1"><p class="q">[At least two agents] Why not one central agent controlling all four lights?</p><div class="a" markdown="1">A central agent would face 4 to the power 4 = 256 joint actions, growing exponentially with junctions, and need all sensor data in one place. Separate agents keep 4 actions each and match real controllers. The price is coordination, which my part adds.</div></div>

<div class="qa" markdown="1"><p class="q">[Roles] What is the role of each agent, and are the roles different?</p><div class="a" markdown="1">Every agent has the same role: pick the next green phase for its own junction to keep its queues and waits low. The roles are symmetric, but the situations differ, because each junction has different neighbours on different sides. In MAPPO the one-hot agent id lets the shared actor behave differently per junction.</div></div>

<div class="qa" markdown="1"><p class="q">[Roles] What does a baseline controller's "agent" do, compared to an RL agent?</p><div class="a" markdown="1">Same interface, `act(obs)` returning one phase per junction, but no learning. Fixed-time follows a timer and ignores the observation. Actuated reads halting vehicles per lane and applies minimum green, gap-out, max green and phase skipping. That shared interface is why evaluation and the website treat all five methods identically.</div></div>

<div class="qa" markdown="1"><p class="q">[Interaction] What kinds of interaction between agents exist in the project?</p><div class="a" markdown="1">Independent: IDQN sees only its 14 local features. Communicative: MAPPO receives neighbours' mean queue as four features. Cooperative: MAPPO's reward adds 0.5 times the neighbours' mean reward. Centralised critic: in MAPPO training the critic sees all four observations, and the actor is shared. Physically, all agents always interact, because cars leaving one junction reach the next.</div></div>

<div class="qa" markdown="1"><p class="q">[Interaction] What exactly is the message an agent receives?</p><div class="a" markdown="1">For each direction N, S, E, W, the neighbour's congestion: the mean of that neighbour's four normalised approach queues, a number from 0 to 1. If there is no junction in that direction, the value is 0. On our grid each junction has two neighbours, so two of the four features are always zero. The environment computes it in `_augment`; the agents do not send it themselves.</div></div>

<div class="qa" markdown="1"><p class="q">[Interaction] How are neighbours discovered?</p><div class="a" markdown="1">In `_build_meta`, for every incoming lane of a junction, we ask SUMO for the edge of that lane and then `getFromJunction` for the junction where the edge starts. If that upstream junction is another agent, it becomes the neighbour in that direction. So the neighbour on the east side of J1 is J2, the one on the south is J5. Nothing is hard-coded.</div></div>

<div class="qa" markdown="1"><p class="q">[Interaction] Write the cooperative reward and explain the 0.5.</p><div class="a" markdown="1">r_i' = r_i + 0.5 x mean over neighbours j of r_j, where r = -(queued + wait/100)/10 on the agent's own lanes. With 0.5 the agent's own junction still counts twice as much as the average neighbour, so credit is clear, but releasing a huge platoon into a neighbour now costs the agent too. A weight of 0 is selfish; a weight near 1 makes the reward almost global and blurs credit.</div></div>

<div class="qa" markdown="1"><p class="q">[Interaction] What is non-stationarity and how does it appear here?</p><div class="a" markdown="1">From one agent's point of view the others are part of the environment, and as they learn, the environment changes. For example, if J1 learns to release long eastbound platoons, J2's arrivals change although J2 did nothing new. In theory IDQN feels it most, because its replay buffer holds transitions generated by older neighbour policies. Communication and the centralised critic are meant to reduce the problem, because the agent or critic can see the neighbours' state directly. In our evaluation, though, IDQN was the best and most reliable controller.</div></div>

<div class="qa" markdown="1"><p class="q">[Interaction] Is our problem a Dec-POMDP?</p><div class="a" markdown="1">Partly. It is decentralised and partially observable, because each agent sees only its own junction plus four neighbour numbers. But a Dec-POMDP has one shared team reward, while our agents each have their own reward, mixed with the neighbours' in MAPPO. The precise name is a partially observable Markov game with neighbour-coupled rewards.</div></div>

<div class="qa" markdown="1"><p class="q">[Interaction] What is credit assignment and how does your design handle it?</p><div class="a" markdown="1">It is the problem of knowing which agent's action caused a change in a shared outcome. A pure global reward hides it; a pure local reward ignores side effects. We keep the local reward dominant and add half of the neighbours' reward, and the centralised critic with the agent id estimates a value per agent, which gives each agent a cleaner advantage signal.</div></div>

<div class="qa" markdown="1"><p class="q">[Interaction] What is a green wave, and did you program one?</p><div class="a" markdown="1">A green wave is consecutive junctions turning green in sequence so a platoon passes without stopping. We did not program offsets. The design makes it learnable: a junction sees how congested each upstream neighbour is, a rough hint that more traffic may be coming, and the cooperative reward makes relieving that neighbour pay. Whether it appears is something we look for in the replays, not a guarantee.</div></div>

<div class="qa" markdown="1"><p class="q">[Interaction] Why does neighbour-only communication scale better than sharing everything?</p><div class="a" markdown="1">The message is always four numbers per agent whatever the city size, and it carries the information that matters in the next few seconds, because traffic moves between adjacent junctions. Full sharing grows with the number of agents and adds mostly irrelevant input. To be precise, in our MAPPO the one-hot id and the critic input still grow with the number of agents, but the communication part does not.</div></div>

<div class="qa" markdown="1"><p class="q">[Both agents and their interaction] What does the MAPPO-noComm ablation remove, and what does it keep?</p><div class="a" markdown="1">It removes the four `nbr_queue` features and the cooperative reward: `main.py` sets `coop_reward=0.5 if comm else 0.0`. It keeps everything else: the same PPO settings, the shared actor, the centralised critic and the same training scenarios. At evaluation `LocalView` cuts observations to the first 14 features.</div></div>

<div class="qa" markdown="1"><p class="q">[Both agents and their interaction] What is the weakness of that ablation?</p><div class="a" markdown="1">It tests the message and the cooperative reward together, so we cannot say which part causes a difference. The clean fix would be two more runs: message without coop, and coop without message. Also, the noComm version still has a centralised critic, so it measures the effect of interaction at execution time and in the reward, not of every form of interaction. And with 3 seeds, the only large difference (surge, one gridlocked seed for MAPPO against two for noComm) is a hint, not a significant result.</div></div>

<div class="qa" markdown="1"><p class="q">[Both agents and their interaction] How would you show that agents actually use the message?</p><div class="a" markdown="1">The ablation compares performance with and without it. SHAP from Member 6 shows each `nbr_queue` feature's contribution to MAPPO's decisions. A counterfactual changing only the neighbour queue is the most direct test. In our run the four `nbr_queue` features have the smallest mean |SHAP| of all 18 MAPPO features (about 0.002 to 0.005, against 0.125 for the top feature), so SHAP gives no sign that MAPPO relies much on the message.</div></div>

<div class="qa" markdown="1"><p class="q">[Baselines] Explain the Actuated controller step by step.</p><div class="a" markdown="1">For each junction it computes the current green time. It keeps the phase if minimum green (10 s) is not over, or if halting vehicles remain on the served lanes and maximum green (40 s through, 15 s left) is not reached. Otherwise it looks at the next three phases in cycle order and switches to the first that has halting vehicles, skipping empty ones. If none has demand, it stays.</div></div>

<div class="qa" markdown="1"><p class="q">[Baselines] What was the bug, and what did you learn?</p><div class="a" markdown="1">`PHASE_SERVES` measured demand on the wrong lane index. Lane 0 is through plus right and lane 1 is left only, so the controller extended phases for the wrong cars and skipped phases that had queues, and it lost even to fixed-time. After fixing it, an early check at seed 100 over 1800 s gave 22.9 s average wait for Actuated against 36.4 s for Fixed at off_peak, but 54.7 s against 46.9 s at peak; the final evaluation confirms the pattern (23.5 s against 38.2 s at off_peak, 61.2 s against 53.2 s at peak). Lesson: test baselines too, and actuated is not always better.</div></div>

<div class="qa" markdown="1"><p class="q">[Baselines] Why can actuated lose to fixed-time at peak?</p><div class="a" markdown="1">We did not measure the cause, so this is a hypothesis. `_demand` counts only halted vehicles, so moving cars read as zero demand and a green can end right after the 10 s minimum when every cross street has a queue. That gives short greens and many 3 s yellows, while the fixed plan's long greens use saturation flow better. This is where learning should help.</div></div>

<div class="qa" markdown="1"><p class="q">[Baselines] What is the real cycle length of your fixed-time plan?</p><div class="a" markdown="1">Nominal greens are 30, 10, 30, 10 s. The timer advances in 5 s decision steps and includes the 3 s yellow, so the thresholds of 33 and 13 s are reached at 35 and 15 s. Each through phase occupies 35 s and each left phase 15 s, so the real greens are about 32 s and 12 s and the cycle is about 100 s. It is not Webster-optimised; Webster would compute C0 = (1.5 L + 5)/(1 - Y) from measured flows.</div></div>

<div class="qa" markdown="1"><p class="q">[GUI bonus] How does the Simulator get its data?</p><div class="a" markdown="1">On load the site calls `/api/health` with a 1.5 s timeout. If the FastAPI backend answers, "Run in SUMO" posts method, scenario, seed and duration to `/api/simulate`, which runs a real SUMO episode and returns frames, decisions with scores and explanations, a halted-vehicle series and KPIs. If not, it loads pre-computed JSON from `public/data/sims`, the badge says "Offline replay", and seed and duration are disabled.</div></div>

<div class="qa" markdown="1"><p class="q">[GUI bonus] Why is the network drawn on a canvas and not with SVG or React elements?</p><div class="a" markdown="1">Efficiency. There can be hundreds of vehicles and we redraw at the screen's frame rate. With SVG or DOM every car is a node to update and React would re-render each frame. The canvas loop reads the playback time from a ref and draws pixels directly, so React only re-renders about every 120 ms for the slider and panels. Charts and controls, which change rarely, stay as SVG and DOM.</div></div>

<div class="qa" markdown="1"><p class="q">[GUI bonus] How does the canvas know the colour of each signal and where each car is?</p><div class="a" markdown="1">Each frame stores SUMO's red-yellow-green state string per light. The network metadata tells which link index belongs to each lane, so we read that one character and draw a green, amber or red bar at the stop line. Cars have stable IDs, so we binary-search the two frames around the current time and interpolate position and heading between them, which gives smooth motion from snapshots taken every 2 simulated seconds.</div></div>

<div class="qa" markdown="1"><p class="q">[GUI bonus] What does the intersection panel show, and why is it useful?</p><div class="a" markdown="1">The phase being served, phase changes, halted cars per approach, the policy probability (MAPPO) or Q-value (IDQN) per phase, and the "Why the last phase change?" box with text, SHAP bars and a counterfactual. Decision, explanation and traffic in one place.</div></div>

<div class="qa" markdown="1"><p class="q">[GUI bonus] What did you do for usability and accessibility?</p><div class="a" markdown="1">A responsive grid, light and dark themes from one token set (the canvas follows too), a reduced-motion rule plus `useReducedMotion`, a keyboard dropdown with ARIA listbox roles, focus outlines, labelled slider and icon buttons, loading skeletons and clear offline errors. The J1/J2/J5/J6 switcher is the keyboard path to the mouse-only canvas.</div></div>

<div class="pagebreak"></div>

## Cheat sheet

<div class="grid2" markdown="1">
<div class="box key" markdown="1">

**Multi-agent part**

- 4 agents: J1, J2, J5, J6, same role, one per junction.
- `_build_meta`: incoming lane, then edge, then `getFromJunction`; upstream agent = neighbour.
- `_augment`: message = mean of neighbour's `queue_N..W` (obs[6:10]); 14 to 18 features; 0 if no neighbour; 2 of 4 always zero on our grid.
- Coop reward: r_i + 0.5 x mean(r_neighbours); `reward_sum` taken before mixing.
- `main.py` line 44: coop 0.5 if comm else 0.
- noComm removes message AND coop, keeps centralised critic; `LocalView` slices to 14.
- Interaction types: independent (IDQN), communicative, cooperative, centralised critic (CTDE).
- Theory words: Markov game, Dec-POMDP (shared reward), non-stationarity, credit assignment, green wave, scaling.

</div>
<div class="box key" markdown="1">

**Baselines**

- `PHASE_SERVES`: 0 NS lane 0, 1 NS lane 1, 2 EW lane 0, 3 EW lane 1. Lane 0 = through+right, lane 1 = left.
- Fixed: 30/10/30/10 nominal, 5 s steps plus 3 s yellow, so 35/15 (real greens about 32/12), cycle about 100 s, no offsets.
- Actuated: min green 10; keep while halting > 0 and below max 40/15; gap-out at 0 halting; skip empty phases; stay if nobody else waits.
- Bug: wrong lane index. Early check after fix, seed 100, 1800 s: off_peak 22.9 vs 36.4 s; peak 54.7 vs 46.9 s (Actuated vs Fixed). Final eval: 23.5 vs 38.2 s; 61.2 vs 53.2 s.
- Webster: C0 = (1.5 L + 5)/(1 - Y); g_i = (C0 - L) y_i / Y.

</div>
<div class="box ok" markdown="1">

**Website**

- Next.js 16, React 19, Tailwind v4, Motion, Recharts, Phosphor, next-themes.
- Tokens in `globals.css`, `.dark` overrides, `@theme inline`, reduced-motion rule.
- `DataProvider`: health check (1.5 s) sets `live`; else static JSON.
- `POST /api/simulate`: lock, validated seed and duration, frames every 2 s, decisions, series, metrics.
- Playback time in a ref; React updates every 120 ms; speeds 1/5/10/25x.

</div>
<div class="box ok" markdown="1">

**Canvas and panels**

- Signal colour = character of SUMO state string at the lane's link index.
- Binary search frame, interpolate x, y, heading (`lerpAngle`).
- Red = incident car, amber = stopped, light = moving.
- Click junction or J-switcher; panel shows probabilities (MAPPO) or Q-values (IDQN) and "why" text, SHAP, counterfactual.
- Compare mode: 2 canvases, one clock, KPI deltas.
- Canvas over SVG: hundreds of cars at full frame rate without React re-renders.

</div>
</div>
