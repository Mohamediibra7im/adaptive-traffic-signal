/** Key parts of each source file, highlighted in the website's code viewer. Lines are found by text, so they survive edits. */
export interface CodeNote {
  match: string; // exact substring of the FIRST line of the block; the first line containing it is used
  lines: number; // how many lines to highlight starting at that line (1 to 25)
  title: string; // at most 6 words
  note: string; // 1 or 2 plain sentences: what this block does and why it matters for the exam
}

export const CODE_NOTES: Record<string, CodeNote[]> = {
  "traffic_rl/env/scenarios.py": [
    {
      match: "ENTRIES = {",
      lines: 13,
      title: "Entry edges and turning shares",
      note: "Maps each of the 8 boundary entry edges to its side and straight-through exit, excludes U-turns, and sends 60% of cars straight with the rest spread evenly over the other exits. This defines the origin-destination pattern behind every scenario.",
    },
    {
      match: "def demand_profile(scenario: str, T: int, rng",
      lines: 24,
      title: "The four demand scenarios",
      note: "Returns time windows of vehicles per hour per entry: constant off_peak, a north-south rush in the middle half for peak, a random two-entry burst for surge, and moderate demand for incident. Know these by heart, they are the test conditions for every controller.",
    },
    {
      match: "for begin, end, vph in demand_profile(",
      lines: 12,
      title: "Poisson flows in the route file",
      note: "Each (entry, exit) pair becomes a SUMO flow with period=\"exp(rate)\", so arrivals are Poisson. The scenario fixes the average demand while the seed changes the exact cars, which is why evaluation uses several seeds.",
    },
    {
      match: "# A broken-down vehicle stops",
      lines: 5,
      title: "Incident: broken-down vehicle",
      note: "Adds a vehicle that stops on the right lane of edge -h12 (junction 1 to 2) for half of the episode, starting at a quarter of it. This creates a local bottleneck that tests whether agents react to blocked capacity.",
    },
  ],
  "traffic_rl/env/traffic_env.py": [
    {
      match: "def __call__(self):",
      lines: 16,
      title: "Local observation (MDP state)",
      note: "Builds the 14 local features in [0, 1]: one-hot green phase, a can-switch flag (min green plus yellow elapsed), elapsed green over 60 s, queue occupancy per approach and mean waiting time per approach over 120 s. This is the state s_i every agent sees.",
    },
    {
      match: "def local_reward(ts):",
      lines: 9,
      title: "Reward: queue plus waiting time",
      note: "r_i = -(halted vehicles + waiting seconds / 100) / 10 on the incoming lanes. There is no explicit switching penalty because every switch already costs a 3 s yellow.",
    },
    {
      match: "self.sumo_env = sumo_rl.SumoEnvironment(",
      lines: 9,
      title: "Action timing and SUMO-RL setup",
      note: "Agents decide every delta_time = 5 s; SUMO-RL inserts a 3 s yellow and ignores switch requests before min green 10 s, so the action (one of 4 green phases) is always safe. max_green=60 is passed but SUMO-RL does not enforce it, and tripinfo output for the KPIs is enabled here.",
    },
    {
      match: "def _augment(self, raw):",
      lines: 9,
      title: "Neighbour communication features",
      note: "When comm is on, each agent gets 4 extra inputs: the mean queue (features 6 to 9) of the upstream neighbour in each direction, or 0 at the border. This is the only information exchange between agents at execution time.",
    },
    {
      match: "self.reward_sum += sum(rew.values())",
      lines: 3,
      title: "Cooperative reward mixing",
      note: "The logged episode reward is summed before mixing, so it stays the local reward. Then each agent's reward becomes its own plus coop times the mean of its neighbours' rewards (coop = 0.5 for MAPPO in main.py).",
    },
    {
      match: "def episode_metrics(self):",
      lines: 18,
      title: "Episode KPIs from tripinfo",
      note: "Closes SUMO and reads tripinfo.xml to compute average waiting, travel and time loss per vehicle (unfinished trips included), throughput, average queue, cumulative reward and switches per hour. All traffic KPIs in the evaluation come from here.",
    },
  ],
  "traffic_rl/env/2x2.net.xml": [
    {
      match: "<edge id=\"-h11\" from=\"0\" to=\"1\" priority=\"1\">",
      lines: 3,
      title: "Two-lane approach edges",
      note: "Every road has two lanes at 13.89 m/s (50 km/h). Edge names encode the grid: h for horizontal, v for vertical, a leading minus for the opposite driving direction.",
    },
    {
      match: "<tlLogic id=\"1\" type=\"static\" programID=\"0\" offset=\"0\">",
      lines: 10,
      title: "Signal program: four green phases",
      note: "Each light has 4 green phases (NS through+right, NS left, EW through+right, EW left), each followed by a 3 s yellow. SUMO-RL takes these green phases as the action set; the static durations here are not used by the agents.",
    },
    {
      match: "<connection from=\"-h11\" to=\"-v12\" fromLane=\"0\"",
      lines: 3,
      title: "Lane use: right/through vs left",
      note: "Lane 0 carries right turns and through traffic, lane 1 is left only. The Actuated baseline relies on this layout to know which lanes a phase serves.",
    },
  ],
  "traffic_rl/agents/dqn.py": [
    {
      match: "class DQNConfig:",
      lines: 11,
      title: "IDQN hyperparameters",
      note: "gamma 0.95, Adam lr 5e-4, batch 64, buffer 50k, learning starts after 500 samples, soft update tau 0.01, and epsilon from 1.0 to 0.05 over 18,000 decisions per agent. Expect questions on why each value was chosen.",
    },
    {
      match: "class ReplayBuffer:",
      lines: 22,
      title: "Experience replay buffer",
      note: "Circular numpy buffer of (s, a, r, s', done) that overwrites the oldest entries and samples uniform random minibatches. Random sampling breaks the correlation between consecutive transitions.",
    },
    {
      match: "def epsilon(self):",
      lines: 9,
      title: "Epsilon-greedy with linear decay",
      note: "Epsilon falls linearly with the number of learning steps; act() picks a random phase with probability epsilon, otherwise the argmax Q-value. greedy=True is used at evaluation time.",
    },
    {
      match: "def learn(self):",
      lines: 14,
      title: "Double DQN target and update",
      note: "The online network picks argmax_a Q(s', a) and the target network evaluates it: y = r + gamma (1 - d) Q_target(s', a*). This reduces the overestimation of plain DQN; the loss is Huber with gradient clipping at norm 10.",
    },
    {
      match: "with torch.no_grad():  # soft update",
      lines: 3,
      title: "Soft target network update",
      note: "After every gradient step the target weights move a small step towards the online weights: theta_target = tau theta + (1 - tau) theta_target with tau 0.01. This keeps the bootstrap target stable.",
    },
    {
      match: "for a, ag in ctrl.agents.items():",
      lines: 6,
      title: "Independent learners, truncation handling",
      note: "Each intersection stores only its own transition and trains its own network, treating the others as part of the environment. done is stored as 0 because the episode ends by a time limit, so bootstrapping continues.",
    },
  ],
  "traffic_rl/agents/ppo.py": [
    {
      match: "class PPOConfig:",
      lines: 12,
      title: "MAPPO hyperparameters",
      note: "gamma 0.95, GAE lambda 0.95, clip 0.2, 8 epochs, minibatch 256, entropy 0.01, value coefficient 0.5, and rewards scaled by 0.1 to keep value targets small.",
    },
    {
      match: "self.actor = mlp(obs_dim + self.n",
      lines: 13,
      title: "Shared actor, centralised critic",
      note: "One actor is shared by all 4 agents (parameter sharing); its input is the local observation plus a one-hot agent id so it can still specialise. The critic sees all agents' observations concatenated plus the id: centralised training, decentralised execution.",
    },
    {
      match: "def act(self, obs, greedy=True):",
      lines: 5,
      title: "Decentralised action selection",
      note: "Each agent's action comes from the shared actor on its own input only. Training samples from the categorical policy, evaluation takes the argmax.",
    },
    {
      match: "# GAE (episode ends by time limit",
      lines: 12,
      title: "Generalised Advantage Estimation",
      note: "Computes delta_t = r_t + gamma V(s_{t+1}) - V(s_t) and accumulates A_t = delta_t + gamma lambda A_{t+1} backwards, bootstrapping from the last value because the episode is truncated. Returns are A + V, and advantages are normalised.",
    },
    {
      match: "for _ in range(cfg.epochs):",
      lines: 15,
      title: "PPO clipped surrogate loss",
      note: "ratio = exp(logp_new - logp_old); the loss takes min(ratio A, clip(ratio, 0.8, 1.2) A) so one update cannot move the policy too far. Total loss = policy loss + 0.5 value MSE - 0.01 entropy.",
    },
    {
      match: "while not done:",
      lines: 10,
      title: "On-policy rollout collection",
      note: "One full episode is collected with the current policy, storing actor and critic inputs, actions, log-probabilities, values and per-agent rewards. Then update() is called once per episode.",
    },
  ],
  "traffic_rl/agents/baselines.py": [
    {
      match: "PHASE_SERVES = {",
      lines: 1,
      title: "Which lanes each phase serves",
      note: "Maps each green phase to its axis and lane index (lane 0 right+through, lane 1 left). The Actuated controller uses it to measure demand per phase.",
    },
    {
      match: "class FixedTime:",
      lines: 21,
      title: "Fixed-time baseline",
      note: "Cycles through the 4 phases with fixed greens of 30, 10, 30, 10 s plus the yellow time, ignoring traffic completely. It is the reference that all improvements are measured against.",
    },
    {
      match: "def _demand(self, a, phase):",
      lines: 6,
      title: "Demand of a phase",
      note: "Counts halted vehicles on the lanes a phase would serve at one intersection. Phases with zero demand are skipped by the Actuated controller.",
    },
    {
      match: "cur, elapsed = ts.green_phase",
      lines: 12,
      title: "Actuated keep-or-advance logic",
      note: "Keeps the current green until min green is over and while vehicles still queue on its lanes, up to a max green of 40 or 15 s. Then it moves to the next phase in cycle order that has demand.",
    },
  ],
  "traffic_rl/evaluation/evaluate.py": [
    {
      match: "class LocalView:",
      lines: 11,
      title: "Local-only input wrapper",
      note: "Controllers trained without communication (IDQN, MAPPO-noComm) receive only the first 14 features of the comm environment's observation. This lets all methods run on the same environment.",
    },
    {
      match: "def load_controller(name, env):",
      lines: 16,
      title: "Loading the five controllers",
      note: "Builds Fixed-time, Actuated, IDQN, MAPPO-noComm and MAPPO with a common act(obs) interface, loading trained weights from models/.",
    },
    {
      match: "def run_episode(env, ctrl, scenario, seed",
      lines: 17,
      title: "One evaluation episode",
      note: "Runs a greedy episode, times every act() call to report milliseconds per decision, and returns the tripinfo KPIs. Real-time feasibility is one of the evaluation criteria.",
    },
    {
      match: "def evaluate_all(seeds=(1000, 1001, 1002)",
      lines: 12,
      title: "Evaluation protocol",
      note: "Every method is run on every scenario with seeds 1000 to 1002, which were never used in training (training uses seeds 0 upward). Same SUMO runs for all methods make the comparison fair.",
    },
    {
      match: "def summary_tables(df):",
      lines: 4,
      title: "KPI aggregation: mean and std",
      note: "Groups results by scenario and method and reports mean and standard deviation of waiting time, travel time, throughput, queue, reward, switches per hour and decision time.",
    },
    {
      match: "# overall improvement vs fixed time",
      lines: 11,
      title: "Improvement vs fixed-time",
      note: "Averages each method over all scenarios and seeds and expresses waiting time as percentage change relative to the Fixed-time baseline.",
    },
  ],
  "traffic_rl/evaluation/plots.py": [
    {
      match: "def smooth(y, k=10):",
      lines: 2,
      title: "Moving-average smoothing",
      note: "10-episode rolling mean used for learning curves and the convergence test. Raw curves are noisy because every training episode is a random scenario.",
    },
    {
      match: "def training_curves():",
      lines: 13,
      title: "Learning curves per algorithm",
      note: "Plots raw and smoothed training reward and waiting time for IDQN, MAPPO and MAPPO-noComm from the training CSVs. Note the reward column is the local reward only.",
    },
    {
      match: "# convergence: first episode where",
      lines: 11,
      title: "Convergence criterion",
      note: "Convergence is the first episode after which the smoothed waiting time stays within 10% of its final level (mean of the last 10 smoothed values). Also records start vs final waiting time, reward stability and training time.",
    },
    {
      match: "def kpi_bars(df):",
      lines: 17,
      title: "KPI comparison bar chart",
      note: "Grouped bars per scenario and method for waiting time, travel time, throughput and queue, with standard deviation over seeds as error bars.",
    },
    {
      match: "def improvement_heatmap(df):",
      lines: 3,
      title: "Improvement heatmap",
      note: "Percentage waiting-time reduction of each method against Fixed-time, per scenario.",
    },
  ],
  "traffic_rl/server/api.py": [
    {
      match: "LOCK = threading.Lock()",
      lines: 15,
      title: "Shared SUMO env and caches",
      note: "One TrafficEnv (with vehicle recording) and cached controllers are shared by all requests, and a lock ensures only one SUMO simulation runs at a time.",
    },
    {
      match: "def explainer(method):",
      lines: 11,
      title: "SHAP background data",
      note: "Builds a SHAP explainer per method from up to 300 logged decision states (or a short peak run if no XAI run exists). The background defines the 'average state' that SHAP values are relative to.",
    },
    {
      match: "def simulate(method, scenario, seed, seconds",
      lines: 25,
      title: "Live simulation endpoint logic",
      note: "Runs one episode, logs every decision with the observation and policy scores, and, when explain is on, attaches a SHAP and counterfactual explanation whenever an RL agent requests a phase change. Returns frames, decisions, a queue time series and KPIs for the GUI.",
    },
    {
      match: "def api_explain(r: ExplainRequest):",
      lines: 14,
      title: "What-if explanation endpoint",
      note: "Validates the agent and observation length, clips the inputs to [0, 1], and either returns policy scores only (fast path for sliders) or a full SHAP, text and counterfactual explanation.",
    },
    {
      match: "def xai_file(name: str):",
      lines: 5,
      title: "Safe figure serving",
      note: "Serves XAI png files only from results/xai, rejecting paths that resolve elsewhere, so the endpoint cannot be used to read arbitrary files.",
    },
  ],
  "traffic_rl/server/export.py": [
    {
      match: "def export_all(seconds=600, seed=3000):",
      lines: 4,
      title: "Static meta and results JSON",
      note: "Writes the network geometry and all evaluation, training and XAI results into web/public/data. This is what the website loads when the Python backend is offline.",
    },
    {
      match: "for method in (\"MAPPO\", \"IDQN\", \"Actuated\", \"Fixed-time\"):",
      lines: 5,
      title: "Pre-computed replays",
      note: "Runs a 600 s simulation with seed 3000 for 4 methods on every scenario, with explanations for the RL methods, and saves each as a sims JSON file used by the offline simulator.",
    },
    {
      match: "figs = WEB_DATA / \"figures\"",
      lines: 4,
      title: "Copy report figures",
      note: "Copies the evaluation and XAI png figures into the website's static data folder.",
    },
  ],
  "traffic_rl/xai/explain.py": [
    {
      match: "def collect(method, scenarios=(\"peak\",), seed=2000",
      lines: 19,
      title: "Logging decisions for XAI",
      note: "Runs a trained controller and records every decision with the full state, the chosen action and what the Actuated baseline would do at the same moment. This dataset feeds SHAP, the surrogate tree and the agreement metric.",
    },
    {
      match: "class ShapExplainer:",
      lines: 17,
      title: "SHAP with KernelExplainer",
      note: "Model-agnostic Kernel SHAP on a 15-cluster k-means background; it explains the probability (MAPPO) or Q-value (IDQN) of the chosen action. Global importance in shap_global is the mean absolute SHAP over 120 decisions.",
    },
    {
      match: "def surrogate(df, env, method, depth=4):",
      lines: 10,
      title: "Decision-tree surrogate and fidelity",
      note: "Trains a depth-4 tree to imitate the policy's actions on 70% of the logged states and measures fidelity as agreement on the held-out 30%, also for depths 1 to 8. Fidelity tells how far the readable rules can be trusted.",
    },
    {
      match: "def counterfactual(ctrl, agent, x, names, action):",
      lines: 12,
      title: "Counterfactual search",
      note: "For each queue, wait and neighbour-queue feature it tries 41 values in [0, 1] and keeps the smallest single-feature change that flips the argmax action. Phase and timing features are not varied.",
    },
    {
      match: "def explain_decision(ctrl, env, ex, agent, x",
      lines: 17,
      title: "Natural-language explanation",
      note: "Combines the top positive SHAP features (reasons for), the most negative ones (against), keep vs switch, and the counterfactual into one readable text. This is what the GUI shows per decision.",
    },
    {
      match: "def flip_analysis(df):",
      lines: 9,
      title: "Phase-flipping failure mode",
      note: "Counts switch requests and quick flips (A, B, A in three consecutive decisions) per agent. It checks the known RL failure mode of oscillating between phases, since the reward has no switch penalty.",
    },
  ],
  "main.py": [
    {
      match: "def cmd_train(args):",
      lines: 7,
      title: "Training entry point",
      note: "Creates models/ and results/ and names the run idqn, mappo or mappo_nocomm from the command line flags.",
    },
    {
      match: "def save(ctrl, hist):",
      lines: 5,
      title: "Checkpoints and training logs",
      note: "Saves the model and the per-episode history CSV every 20 episodes and at the end; these CSVs drive the learning curves and convergence analysis.",
    },
    {
      match: "if args.algo == \"dqn\":",
      lines: 9,
      title: "Training configurations",
      note: "IDQN trains on the mixed scenario curriculum with local observations only. MAPPO trains with neighbour communication and cooperative reward 0.5; the --no-comm ablation turns off both.",
    },
    {
      match: "t = sub.add_parser(\"train\")",
      lines: 6,
      title: "CLI defaults",
      note: "Training defaults to 60 episodes of 1800 s; evaluation to 3 seeds of 3600 s. These are code defaults, so check which values the reported runs actually used.",
    },
  ],
  "web/src/app/page.tsx": [
    {
      match: "function HeroReplay() {",
      lines: 25,
      title: "Hero replay from static data",
      note: "Fetches the pre-exported MAPPO peak run from /data/sims and drives the canvas with a requestAnimationFrame clock at 6x speed stored in a ref. It works without the Python backend.",
    },
    {
      match: "const headline = useMemo(() => {",
      lines: 22,
      title: "Headline numbers from evaluation",
      note: "Picks the RL method with the lowest mean waiting time from results.eval and computes its percentage change against Fixed-time and Actuated, overall and per scenario. Numbers are derived live from the evaluation rows, not hard-coded.",
    },
    {
      match: "{headline.perScenario.map((p) => (",
      lines: 13,
      title: "Per-scenario improvement bars",
      note: "Draws one animated bar per scenario with the best RL method's waiting-time reduction against Fixed-time.",
    },
  ],
  "web/src/app/simulator/page.tsx": [
    {
      match: "const run = useCallback(async () => {",
      lines: 18,
      title: "Live or offline simulation run",
      note: "Requests one run per selected method through runSimulation, which calls the backend when live and otherwise loads a pre-computed JSON. If a combination was not exported, it shows a message to start the backend.",
    },
    {
      match: "if (!playing) return;",
      lines: 22,
      title: "Playback clock outside React",
      note: "Advances the simulation time in a ref with requestAnimationFrame at the chosen speed, and only updates React state about every 120 ms. The canvas reads the ref directly, so animation stays smooth.",
    },
    {
      match: "function IntersectionPanel({ run, agent",
      lines: 9,
      title: "Decision lookup for one junction",
      note: "Finds the current frame by binary search, the latest decision before the playback time and the latest explained phase change for the selected junction. Switches here count every request that differs from the current phase.",
    },
    {
      match: "{isRl && current?.scores && (",
      lines: 8,
      title: "Policy scores display",
      note: "Shows MAPPO's action probabilities directly and IDQN's Q-values min-max scaled, highlighting the chosen phase.",
    },
    {
      match: "function KpiPanel({ runs }: { runs: SimResult[] }) {",
      lines: 6,
      title: "Side-by-side KPI comparison",
      note: "Shows the episode KPIs of the run and, in compare mode, the percentage difference to the second method, coloured by whether lower or higher is better.",
    },
  ],
  "web/src/components/network-canvas.tsx": [
    {
      match: "function frameIndex(frames: Frame[], time: number) {",
      lines: 10,
      title: "Binary search for the frame",
      note: "Finds the last recorded frame at or before the playback time in O(log n). Frames are recorded every 2 simulated seconds.",
    },
    {
      match: "const resize = () => {",
      lines: 16,
      title: "World to screen mapping",
      note: "Fits the network view into the canvas with device-pixel-ratio scaling, and maps SUMO coordinates to pixels with the y axis flipped because SUMO's y points up.",
    },
    {
      match: "const time = timeRef.current ?? 0;",
      lines: 5,
      title: "Interpolation factor between frames",
      note: "Reads the time from the shared ref and computes k in [0, 1] between the two closest frames, so motion is smooth even though frames are 2 s apart.",
    },
    {
      match: "// signal heads at the stop line",
      lines: 16,
      title: "Signal heads from SUMO state",
      note: "For every controlled lane it reads that link's character in the light's state string (G, y or r) and draws a coloured bar at the stop line.",
    },
    {
      match: "// vehicles, interpolated between the two",
      lines: 24,
      title: "Vehicle interpolation and colouring",
      note: "Matches vehicles by stable id across frames, interpolates position and heading, and colours stopped cars with the accent colour and the incident car red.",
    },
    {
      match: "const onClick = (e: MouseEvent) => {",
      lines: 15,
      title: "Click to select a junction",
      note: "Selects the nearest traffic light within a radius of the click, which drives the intersection panel in the simulator.",
    },
  ],
  "web/src/app/results/page.tsx": [
    {
      match: "function meanStd(rows: EvalRow[], k: Kpi) {",
      lines: 6,
      title: "Mean and sample standard deviation",
      note: "Computes the mean and sample standard deviation of a KPI over evaluation rows, used for tables and error bars.",
    },
    {
      match: "const overall = useMemo(() => {",
      lines: 17,
      title: "Overall comparison table data",
      note: "For every method averages waiting time, travel time, throughput, switches and ms per decision over all scenarios and seeds, and the percentage change in waiting time against Fixed-time.",
    },
    {
      match: "const barData = scenarios.map((s) => {",
      lines: 9,
      title: "Per-scenario bar data",
      note: "Builds one row per scenario with mean and standard deviation for each method on the selected KPI, feeding the grouped bar chart with error bars.",
    },
    {
      match: "const curveData = useMemo(() => {",
      lines: 15,
      title: "Smoothed training curves",
      note: "Applies the same 10-episode moving average as plots.py to each method's training log for waiting time or reward.",
    },
    {
      match: "{Object.entries(results.convergence ?? {}).map",
      lines: 16,
      title: "Convergence summary",
      note: "Shows per method the episode at which training converged, waiting time of the first vs last episodes, and training time, read from convergence.csv.",
    },
  ],
  "web/src/app/explain/page.tsx": [
    {
      match: "const globalData = Object.entries(shapGlobal",
      lines: 6,
      title: "Global SHAP and fidelity data",
      note: "Takes the top 10 features by mean absolute SHAP and the surrogate fidelity for each tree depth from the exported XAI report.",
    },
    {
      match: "{rep.examples.map((e, i) => (",
      lines: 15,
      title: "Explained real decisions",
      note: "One card per logged decision: keep or switch, the text explanation, top SHAP bars, what the Actuated controller would have chosen, and the counterfactual.",
    },
    {
      match: "const sliders = featureNames.filter(",
      lines: 10,
      title: "What-if state vector",
      note: "Sliders control queues, waits, neighbour queues and elapsed green; the phase one-hot comes from the selected phase and can_switch is fixed to 1. The vector has the same order as the environment's features.",
    },
    {
      match: "if (timer.current) clearTimeout(timer.current);",
      lines: 11,
      title: "Debounced fast policy query",
      note: "Every slider change asks for the policy scores without SHAP after a 120 ms debounce: from /api/explain when the backend runs, otherwise from the exported network running in the browser (lib/policy.ts).",
    },
    {
      match: "const runShap = async () => {",
      lines: 10,
      title: "Full SHAP explanation on demand",
      note: "Asks for the full explanation with the selected phase as phase_before: text, SHAP values and a counterfactual. With the backend this is Kernel SHAP; offline it is a seeded Monte Carlo Shapley estimate in the browser against the same k-means background. Kept on a button because both take a moment.",
    },
    {
      match: "{!live && (",
      lines: 6,
      title: "Offline mode note",
      note: "Without the backend the lab still works: the trained weights exported by export-web run in the browser, and this note tells the user that SHAP is then a sampled estimate.",
    },
  ],
};
