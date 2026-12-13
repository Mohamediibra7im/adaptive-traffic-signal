/** The six team members, what each one built, and the explanation shown on /team/[slug]. */

export type IconKey = "env" | "dqn" | "mappo" | "mas" | "eval" | "xai";

export interface Member {
  slug: string;
  name: string;
  id: string;
  role: string;
  icon: IconKey;
  tags: string[];
  summary: string;
  page?: { label: string; href: string };
  rubric: string[];
  built: { title: string; body: string }[];
  ideas: { title: string; body: string; formula?: string }[];
  files: { path: string; what: string }[];
  decisions: { choice: string; why: string }[];
  worksWith: { slug: string; on: string }[];
  questions: { q: string; a: string }[];
}

export const TEAM: Member[] = [
  {
    slug: "environment",
    name: "Mahmoud Gamal Talaat",
    id: "",
    role: "Traffic environment and MDP",
    icon: "env",
    tags: ["SUMO", "MDP design", "Demand scenarios"],
    summary:
      "Built the world every agent lives in: the SUMO road network, four demand scenarios, and the multi-agent environment that turns raw simulation data into observations, actions, rewards and end-of-episode metrics.",
    page: { label: "Overview page", href: "/" },
    rubric: ["At least two agents", "Agents' roles and responsibilities", "Final system functionality"],
    built: [
      { title: "Road network", body: "A 2x2 grid of four signalised junctions (J1, J2, J5, J6) with two lanes per approach: lane 0 for straight and right, lane 1 for left turns." },
      { title: "Four demand scenarios", body: "Poisson arrivals for off-peak, morning peak (north-south flow more than doubles), surge (two random entries get +700 veh/h) and incident (a broken-down car blocks one lane)." },
      { title: "Multi-agent environment", body: "TrafficEnv wraps SUMO-RL with one agent per traffic light, builds each agent's 14-number observation and computes its reward every 5 seconds." },
      { title: "Episode metrics", body: "Reads SUMO's tripinfo output after every episode: average waiting time, travel time, time loss and throughput, including vehicles that had not finished." },
      { title: "Speed-up", body: "Replaced per-vehicle TraCI calls with per-lane aggregates, cutting a 30-minute episode from 16.8 s to 6.1 s of computation." },
    ],
    ideas: [
      { title: "Markov decision process", body: "Each agent sees a state, picks an action, receives a reward and moves to a new state. With four agents sharing one road network it becomes a Markov game where each light only sees part of the world.", formula: String.raw`\mathcal{M} = (\mathcal{S},\, \mathcal{A},\, P,\, R,\, \gamma), \qquad \gamma = 0.95` },
      { title: "Observation (14 numbers)", body: "Current green phase as one-hot (4), whether the minimum green has passed (1), how long the green has lasted (1), queue length per approach N/S/E/W (4) and average waiting time per approach (4)." },
      { title: "Reward", body: "Fewer stopped cars and shorter waits give a higher reward. Switching costs a 3 s yellow where nobody moves, so changing phase too often is punished automatically.", formula: String.raw`r_t = -\frac{1}{10}\left( n^{\text{queued}}_t + \frac{w_t}{100} \right)` },
      { title: "Poisson arrivals", body: "Cars arrive at random times with a fixed average rate, which is the standard model for independent arrivals. In SUMO this is period=\"exp(rate)\" on each flow.", formula: String.raw`P(\text{gap} > t) = e^{-\lambda t}, \qquad \mathbb{E}[\text{gap}] = \frac{1}{\lambda}` },
    ],
    files: [
      { path: "traffic_rl/env/scenarios.py", what: "Network file, entry and exit roads, demand profile per scenario, route generation, the incident vehicle" },
      { path: "traffic_rl/env/traffic_env.py", what: "TrafficEnv: observation, reward, step, neighbour discovery, snapshots for the website, tripinfo metrics" },
      { path: "traffic_rl/env/2x2.net.xml", what: "The SUMO road network (4 junctions, 4 green phases each)" },
      { path: "web/src/app/page.tsx", what: "Overview page of the website" },
    ],
    decisions: [
      { choice: "Queue and waiting-time features instead of a camera-like image of the road", why: "Small, interpretable inputs train faster and make the SHAP explanations readable." },
      { choice: "Decisions every 5 s with a 10 s minimum green", why: "Realistic signal timing and it stops the agents from flickering the lights." },
      { choice: "Training on a random scenario each episode", why: "One policy has to cope with every traffic pattern instead of overfitting to one." },
      { choice: "SUMO-RL in multi-agent mode instead of the PettingZoo wrapper", why: "The PettingZoo wrapper was broken with the installed version, the native mode gives the same per-agent interface." },
    ],
    worksWith: [
      { slug: "idqn", on: "observation size and reward scale" },
      { slug: "mappo", on: "observation size and reward scale" },
      { slug: "coordination", on: "neighbour features added on top of the 14 local ones" },
    ],
    questions: [
      { q: "Why is the problem multi-agent and not one big agent?", a: "One agent controlling all four lights would need 4^4 = 256 joint actions and the whole network state. One agent per junction keeps each decision small, scales to more junctions, and matches how real controllers are installed." },
      { q: "Why does the reward not include an explicit switching penalty?", a: "Every switch already costs 3 s of yellow where no car moves, which increases queues and waiting time, so the reward punishes unnecessary switching on its own." },
      { q: "Why are training episodes 30 minutes and evaluation episodes 60?", a: "Shorter episodes give more updates per hour of computation during training. Evaluation uses a full hour so the results include the whole rush-hour or incident cycle." },
      { q: "What does write-unfinished mean for the metrics?", a: "Vehicles still in the network when the episode ends are included in tripinfo, so a controller cannot look good by leaving cars stuck in long queues." },
    ],
  },
  {
    slug: "idqn",
    name: "Yahia Khaled Zidan",
    id: "",
    role: "RL technique 1: Independent Double DQN",
    icon: "dqn",
    tags: ["Deep Q-learning", "Replay buffer", "Target network"],
    summary:
      "Implemented the first reinforcement-learning technique: four Double DQN agents, one per junction, each learning a Q-value for every phase from its own local observation and its own replay memory.",
    rubric: ["First RL algorithm", "Both RL algorithms work", "Comparison of the two techniques"],
    built: [
      { title: "Q-network", body: "A small neural network that takes the 14-number observation and outputs one Q-value per green phase; the agent picks the phase with the highest value." },
      { title: "Replay buffer", body: "Stores past transitions (state, action, reward, next state) and trains on random mini-batches, which breaks the correlation between consecutive steps." },
      { title: "Double DQN target", body: "The online network chooses the best next action and a slowly updated target network scores it, which removes the over-estimation of plain DQN." },
      { title: "Exploration schedule", body: "Epsilon-greedy: random phases at first, decaying linearly to mostly greedy choices over 18,000 steps." },
      { title: "Training loop and checkpoints", body: "Trains the four agents together for 100 episodes and saves models/idqn.pt every 20 episodes." },
    ],
    ideas: [
      { title: "Q-learning", body: "Q(s, a) estimates the total discounted reward of taking action a in state s and acting well afterwards. The Bellman equation turns that into a regression target.", formula: String.raw`y = r + \gamma \, Q_{\theta^-}\!\Big(s',\, \arg\max_{a'} Q_{\theta}(s', a')\Big)` },
      { title: "Why a target network", body: "If the network chased its own moving prediction, training would oscillate. The target network follows the online one slowly with a soft update.", formula: String.raw`\theta^- \leftarrow \tau\,\theta + (1-\tau)\,\theta^-, \qquad \tau = 0.01` },
      { title: "Huber loss", body: "Behaves like squared error for small errors and like absolute error for large ones, so a few surprising rewards cannot blow up the gradients.", formula: String.raw`L(e) = \begin{cases} \tfrac{1}{2}e^2 & |e| \le 1 \\ |e| - \tfrac{1}{2} & \text{otherwise} \end{cases}, \qquad e = Q_\theta(s,a) - y` },
      { title: "Independent learners", body: "Each junction treats the other three as part of the environment. That is simple and scalable, but the environment then changes as the neighbours learn (non-stationarity)." },
    ],
    files: [
      { path: "traffic_rl/agents/dqn.py", what: "DQNConfig, ReplayBuffer, DQNAgent, IDQN wrapper and the train_idqn loop" },
      { path: "main.py", what: "Command line: train --algo dqn starts IDQN training on the mixed scenarios with local observations only" },
      { path: "models/idqn.pt", what: "The trained Q-networks of the four agents (binary checkpoint)" },
    ],
    decisions: [
      { choice: "Double DQN instead of plain DQN", why: "Plain DQN over-estimates Q-values because the same network picks and scores the next action." },
      { choice: "Soft target update (tau 0.01)", why: "Smoother than copying the network every N steps, so learning is more stable." },
      { choice: "One network per junction, no communication", why: "This is the independent-learner baseline that MAPPO's sharing and communication are compared against." },
      { choice: "100 episodes instead of 300", why: "Each DQN episode does about 30 times more gradient updates than a PPO episode. The comparison therefore also uses the waiting time at episode 100, an equal budget." },
    ],
    worksWith: [
      { slug: "environment", on: "observation and reward" },
      { slug: "evaluation", on: "loading and running the trained model" },
      { slug: "xai", on: "Q-values explained by SHAP" },
    ],
    questions: [
      { q: "What is the difference between DQN and Double DQN?", a: "Plain DQN uses the max over the target network for both choosing and scoring the next action, which is biased upwards. Double DQN chooses with the online network and scores with the target network." },
      { q: "Why is the replay buffer important?", a: "Consecutive traffic states are almost identical. Sampling random past transitions gives the network varied, less correlated mini-batches and lets every experience be reused many times." },
      { q: "What does gamma = 0.95 mean here?", a: "Rewards are discounted by 5% per decision. With 5 s decisions the agent effectively plans about 20 steps, roughly 100 seconds ahead, which is about one signal cycle." },
      { q: "Why is IDQN a weaker multi-agent method than MAPPO?", a: "Each agent learns alone, sees no neighbour information and its environment keeps changing as the others learn. MAPPO shares experience, uses a centralised critic and adds neighbour communication." },
    ],
  },
  {
    slug: "mappo",
    name: "Mohamed Ibrahim Omar",
    id: "",
    role: "RL technique 2: Multi-Agent PPO",
    icon: "mappo",
    tags: ["Policy gradient", "Centralised critic", "Parameter sharing"],
    summary:
      "Implemented the second reinforcement-learning technique: Multi-Agent PPO with one actor shared by the four junctions and a centralised critic that sees the whole network during training only.",
    rubric: ["Second RL algorithm", "Agents' interaction and decision-making", "Comparison of the two techniques"],
    built: [
      { title: "Shared actor", body: "One policy network for all four junctions, with a one-hot agent id in its input, so it learns from four times more data and can still behave differently per junction." },
      { title: "Centralised critic", body: "Estimates how good the global situation is from every agent's observation. It is only used to train, so execution stays fully decentralised (CTDE)." },
      { title: "PPO update", body: "Collects a batch of experience, computes advantages with GAE, then runs 8 epochs of clipped updates on mini-batches of 256." },
      { title: "MAPPO-noComm ablation", body: "The same algorithm trained without neighbour information or cooperative reward, to measure what communication adds." },
      { title: "Training", body: "300 episodes for each variant, checkpointed every 20 episodes to models/mappo.pt and models/mappo_nocomm.pt." },
    ],
    ideas: [
      { title: "Policy gradient", body: "Instead of learning values and acting greedily, the actor directly outputs a probability for each phase and is pushed towards actions that turned out better than expected.", formula: String.raw`\nabla_\theta J(\theta) = \mathbb{E}\big[\nabla_\theta \log \pi_\theta(a \mid s)\, \hat{A}(s, a)\big]` },
      { title: "PPO clipping", body: "Limits how far one update can move the policy, which keeps training stable without the cost of trust-region methods.", formula: String.raw`\begin{gathered} L^{\text{CLIP}}(\theta) = \mathbb{E}_t\Big[\min\big(\rho_t \hat{A}_t,\; \operatorname{clip}(\rho_t,\, 0.8,\, 1.2)\, \hat{A}_t\big)\Big] \\ \rho_t = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\text{old}}}(a_t \mid s_t)} \end{gathered}` },
      { title: "Generalised Advantage Estimation", body: "Mixes short and long-horizon estimates of how much better an action was than average; lambda trades bias against variance.", formula: String.raw`\begin{gathered} \hat{A}_t = \sum_{k \ge 0} (\gamma\lambda)^k\, \delta_{t+k}, \qquad \lambda = 0.95 \\ \delta_t = r_t + \gamma V(s_{t+1}) - V(s_t) \end{gathered}` },
      { title: "Centralised training, decentralised execution", body: "The critic sees everything during training, which helps with credit assignment between agents, but each light acts only on its own observation when deployed." },
    ],
    files: [
      { path: "traffic_rl/agents/ppo.py", what: "PPOConfig, the MAPPO module (actor, critic, act, action_probs, update with GAE) and train_mappo" },
      { path: "main.py", what: "Command line: train --algo ppo starts MAPPO, add --no-comm for the ablation" },
      { path: "models/mappo.pt", what: "The trained MAPPO policy (binary checkpoint); mappo_nocomm.pt holds the ablation" },
    ],
    decisions: [
      { choice: "Parameter sharing across junctions", why: "The four junctions face the same kind of problem; sharing gives four times the data per update." },
      { choice: "Centralised critic", why: "Reduces the non-stationarity that independent learners suffer from and helps assign credit between agents." },
      { choice: "Entropy bonus 0.01", why: "Keeps some exploration so the policy does not collapse to one phase too early." },
      { choice: "Greedy action at evaluation", why: "Deterministic test runs make results reproducible; sampling is only used while training." },
    ],
    worksWith: [
      { slug: "coordination", on: "neighbour features and cooperative reward" },
      { slug: "evaluation", on: "loading and running the trained policy" },
      { slug: "xai", on: "action probabilities explained by SHAP" },
    ],
    questions: [
      { q: "Why is PPO on-policy and what does that cost?", a: "PPO only learns from data collected by the current policy, so old experience is thrown away after each update. That makes it less sample-efficient than DQN but usually more stable." },
      { q: "What would happen without the clip?", a: "A single large advantage could push the policy very far in one update, which often destroys what it had learned. The clip bounds the probability ratio to 0.8 to 1.2." },
      { q: "Why does the actor need an agent id if parameters are shared?", a: "The junctions are not identical: corner positions and neighbours differ. The one-hot id lets one network specialise its behaviour per junction." },
      { q: "Why is MAPPO's training reward not comparable to IDQN's?", a: "MAPPO trains on its local reward plus half its neighbours' reward, so the number is on a different scale. The methods are compared on waiting time and on the local reward measured in evaluation." },
    ],
  },
  {
    slug: "coordination",
    name: "Mariam Mohamed Ali El-Naqeeb",
    id: "",
    role: "Multi-agent coordination, baselines and the simulator",
    icon: "mas",
    tags: ["Agent communication", "Baselines", "Live simulator"],
    summary:
      "Made the agents work together and gave them something to beat: neighbour communication and a cooperative reward, the Fixed-time and Actuated controllers, and the interactive simulator page of the website.",
    page: { label: "Simulator page", href: "/simulator" },
    rubric: ["Agents' interaction and decision-making", "Both agents and their interaction", "GUI bonus"],
    built: [
      { title: "Neighbour discovery", body: "Finds which junction lies north, south, east and west of each light directly from the road network." },
      { title: "Communication", body: "Adds the queue length at each neighbouring junction to the observation (14 to 18 numbers), so a light can react to traffic heading its way." },
      { title: "Cooperative reward", body: "MAPPO agents also receive half of their neighbours' average reward, so flooding the next junction is no longer free." },
      { title: "Two baselines", body: "Fixed-time (nominal 30/10/30/10 s greens, about 32/12 s in practice because decisions come every 5 s) and Actuated control (keeps green while cars keep arriving, up to 40 s, and skips empty phases)." },
      { title: "Simulator page", body: "Canvas rendering of the network with moving vehicles and live signals, side-by-side comparison, playback controls and a per-junction panel that explains each switch." },
    ],
    ideas: [
      { title: "Ways agents can interact", body: "Our system uses three: communication (neighbour queues), cooperation (shared reward term) and a centralised critic during training. IDQN is the fully independent reference.", formula: String.raw`\tilde{r}_i = r_i + 0.5 \cdot \frac{1}{|\mathcal{N}(i)|} \sum_{j \in \mathcal{N}(i)} r_j` },
      { title: "Why neighbours only", body: "Cars leaving one junction arrive at the next one. Talking to direct neighbours captures that effect and still scales to large grids." },
      { title: "Actuated control", body: "The classic adaptive controller: a green is extended while vehicles keep coming and ends at a gap or at the maximum green. It is the realistic baseline to beat." },
      { title: "Ablation", body: "MAPPO-noComm removes communication and the cooperative reward. Comparing it with full MAPPO isolates what the interaction between agents contributes." },
    ],
    files: [
      { path: "traffic_rl/env/traffic_env.py", what: "_build_meta, _augment and step: neighbour discovery, the 4 communication features and the cooperative reward" },
      { path: "traffic_rl/agents/baselines.py", what: "FixedTime and Actuated controllers" },
      { path: "web/src/app/simulator/page.tsx", what: "Simulator page: controls, playback, junction panel, KPIs and queue chart" },
      { path: "web/src/components/network-canvas.tsx", what: "Canvas renderer for roads, signals and vehicles" },
    ],
    decisions: [
      { choice: "Share queue lengths, not the full neighbour state", why: "Four numbers carry the information that matters (traffic coming your way) without blowing up the input size." },
      { choice: "Cooperative weight 0.5", why: "Strong enough to make agents care about neighbours, weak enough that each still owns its junction." },
      { choice: "Canvas instead of SVG for vehicles", why: "Hundreds of moving cars redraw 60 times a second; canvas stays smooth where SVG or DOM nodes would stutter." },
      { choice: "Offline replay fallback", why: "The website works without the Python backend by replaying pre-computed SUMO runs." },
    ],
    worksWith: [
      { slug: "mappo", on: "communication features and cooperative reward" },
      { slug: "environment", on: "neighbour layout and observations" },
      { slug: "evaluation", on: "simulation data format for the website" },
    ],
    questions: [
      { q: "How do the agents interact in this project?", a: "Through neighbour messages (each light sees its neighbours' queues), through the cooperative reward term, and through MAPPO's centralised critic during training. IDQN agents do not interact, which is why they serve as the independent reference." },
      { q: "How do you know communication helps?", a: "By the ablation: MAPPO and MAPPO-noComm use the same algorithm and training budget, so the difference in waiting time between them is the effect of communication plus the cooperative reward." },
      { q: "Why was Actuated worse than Fixed-time at first?", a: "The lane mapping was wrong: lane 1 is the left-turn lane. After fixing it Actuated won clearly off-peak, but still lost to Fixed-time in the peak sanity run, which shows simple rules are not always better." },
      { q: "What makes the simulator page usable?", a: "One clear control row, a visual map you can click, a panel that explains the selected junction in words, keyboard-accessible dropdowns, responsive layout for phones and both light and dark themes." },
    ],
  },
  {
    slug: "evaluation",
    name: "Maram Mahmoud Taha",
    id: "",
    role: "Evaluation, experiments, backend and results",
    icon: "eval",
    tags: ["Experimental protocol", "KPIs", "FastAPI"],
    summary:
      "Designed how the controllers are tested and compared, produced every table and figure, and connected the Python system to the website through a FastAPI backend and a static export.",
    page: { label: "Results page", href: "/results" },
    rubric: ["Two evaluation methods with results", "Results analysis and interpretation", "Integration of all components"],
    built: [
      { title: "Evaluation protocol", body: "Every controller runs on all four scenarios with three held-out seeds, one simulated hour each, with deterministic policies." },
      { title: "Traffic KPIs", body: "Average waiting time, travel time, time loss, throughput, average queue and phase switches per hour, from SUMO's own trip records." },
      { title: "Learning analysis", body: "Training curves, convergence (when the smoothed waiting time settles within 10% of its final level) and an equal-budget comparison at episode 100." },
      { title: "Execution time", body: "Milliseconds per decision for every controller, and wall-clock training time for each RL method." },
      { title: "Backend and export", body: "FastAPI endpoints for live simulation, results and explanations, plus an export that lets the website run with no backend at all." },
    ],
    ideas: [
      { title: "Why several seeds and scenarios", body: "One run can be lucky. Repeating each test with different random traffic and under different conditions shows whether a difference is real and where each controller is strong or weak." },
      { title: "Mean and standard deviation", body: "Results are reported as mean plus or minus standard deviation over seeds; the error bars on the Results page show this spread.", formula: String.raw`\bar{x} \pm s, \qquad s = \sqrt{\frac{1}{n-1}\sum_{i=1}^{n} (x_i - \bar{x})^2}, \quad n = 3 \text{ seeds}` },
      { title: "Convergence", body: "Measures how many training episodes a method needs before its performance stops changing much, a direct measure of learning speed.", formula: String.raw`e^{*} = \min\big\{\, e : |\bar{w}_{e'} - \bar{w}_{\text{final}}| \le 0.1\, \bar{w}_{\text{final}} \;\; \forall e' \ge e \,\big\}` },
      { title: "Comparable reward", body: "The cumulative reward in evaluation is computed without MAPPO's cooperative term, so every method is scored on the same scale." },
    ],
    files: [
      { path: "traffic_rl/evaluation/evaluate.py", what: "Controller loading, run_episode, evaluate_all and the summary tables" },
      { path: "traffic_rl/evaluation/plots.py", what: "Training curves, convergence table, KPI bars and improvement heat-map" },
      { path: "traffic_rl/server/api.py", what: "REST API for the website: live simulation, results and explanations" },
      { path: "traffic_rl/server/export.py", what: "Static data export so the website runs without the backend" },
      { path: "main.py", what: "Command line that ties training, evaluation, plots, XAI, demo and serving together" },
      { path: "web/src/app/results/page.tsx", what: "Results page of the website" },
    ],
    decisions: [
      { choice: "Held-out evaluation seeds", why: "Testing on traffic the agents never trained on measures generalisation, not memorisation." },
      { choice: "SUMO tripinfo as the source of KPIs", why: "Uses the simulator's own per-vehicle records, which are standard in traffic research." },
      { choice: "Static export next to a live API", why: "The demo cannot fail because a server is down; live mode is an extra, not a requirement." },
      { choice: "One SUMO run at a time behind a lock", why: "Keeps the backend stable on a small machine instead of starting many heavy simulations at once." },
    ],
    worksWith: [
      { slug: "idqn", on: "loading the trained Q-networks" },
      { slug: "mappo", on: "loading the trained policies" },
      { slug: "coordination", on: "simulation data shown in the simulator" },
    ],
    questions: [
      { q: "Which evaluation methods did you use and why?", a: "Traffic KPIs (waiting time, travel time, throughput), average cumulative reward, convergence analysis and execution time. Together they cover how well, how reliably, how fast to learn and how cheap to run." },
      { q: "Why only three seeds?", a: "Each run is a full simulated hour for five controllers in four scenarios, 60 runs in total. Three seeds show the spread; more seeds would make the comparison statistically stronger and is the first thing we would add." },
      { q: "Why is waiting time the main KPI?", a: "It is what drivers feel and what the reward targets. Travel time and throughput are checked alongside so a controller cannot cut waiting by blocking cars from entering." },
      { q: "How are all components integrated?", a: "One command line drives the environment, both algorithms, evaluation, plots and XAI, and one backend serves the trained agents, live simulations and explanations to the website." },
    ],
  },
  {
    slug: "xai",
    name: "Dai Abdelhamid Gebril",
    id: "",
    role: "Explainable AI",
    icon: "xai",
    tags: ["SHAP", "Decision-tree surrogate", "Counterfactuals"],
    summary:
      "Opened up the neural policies: explains each traffic-light decision with SHAP attributions, summarises the whole policy as readable rules, and answers 'what would have to change for a different decision?'",
    page: { label: "Explainability page", href: "/explain" },
    rubric: ["At least two XAI methods", "Explanation of actual agent decisions"],
    built: [
      { title: "SHAP explanations", body: "KernelSHAP with a k-means background shows how much each observation feature pushed a decision, for single decisions and on average." },
      { title: "Decision-tree surrogate", body: "A depth-4 tree trained to imitate the policy on logged decisions, turned into if-then rules, with its fidelity measured on held-out decisions." },
      { title: "Counterfactuals", body: "Finds the smallest single-feature change that would flip a decision, for example 'if the north queue were 4 cars shorter it would keep east-west green'." },
      { title: "Plain-language explanations", body: "Turns the numbers into sentences about queues and waiting times that a traffic engineer can read." },
      { title: "Explainability page", body: "Global importance chart, fidelity by tree depth, real decision cards and a what-if lab with live sliders." },
    ],
    ideas: [
      { title: "Shapley values", body: "From cooperative game theory: each feature's contribution is its average marginal effect over all orders in which features could be added. The contributions add up to the model output.", formula: String.raw`\phi_j = \sum_{S \subseteq F \setminus \{j\}} \frac{|S|!\,(|F| - |S| - 1)!}{|F|!}\,\big[f(S \cup \{j\}) - f(S)\big]` },
      { title: "Fidelity", body: "A surrogate is only useful if it behaves like the policy. Fidelity is how often the tree picks the same phase as the agent on decisions it was not trained on.", formula: String.raw`\text{fidelity} = \frac{1}{N}\sum_{i=1}^{N} \mathbb{1}\big[\,\text{tree}(s_i) = \pi(s_i)\,\big] \quad \text{(held-out decisions)}` },
      { title: "Counterfactual explanations", body: "Instead of 'why', they answer 'what would change the decision', which is often the most actionable explanation for people." },
      { title: "Trust checks", body: "Agreement with the actuated controller and an analysis of quick phase flips show whether the agents behave sensibly, not only accurately." },
    ],
    files: [
      { path: "traffic_rl/xai/explain.py", what: "Decision logging, SHAP, surrogate tree, counterfactuals, text explanations and the XAI report" },
      { path: "results/xai/xai_results.md", what: "Summary report: SHAP ranking, tree rules, fidelity and explained decisions" },
      { path: "web/src/app/explain/page.tsx", what: "Explainability page and the what-if lab" },
    ],
    decisions: [
      { choice: "KernelSHAP rather than a gradient method", why: "Model-agnostic, so the same method explains both IDQN and MAPPO." },
      { choice: "Depth-4 tree", why: "Deep enough to be faithful, shallow enough to read as a handful of rules." },
      { choice: "Single-feature counterfactuals", why: "Easy to state and to check; multi-feature changes are harder to interpret." },
      { choice: "Explaining real logged decisions", why: "The assignment asks for explanations of actual agent decisions, not hypothetical inputs." },
    ],
    worksWith: [
      { slug: "idqn", on: "Q-values as the explained output" },
      { slug: "mappo", on: "action probabilities as the explained output" },
      { slug: "evaluation", on: "XAI results served to the website" },
    ],
    questions: [
      { q: "Which XAI methods did you implement?", a: "SHAP for feature attributions, a decision-tree surrogate for global rules, and counterfactual explanations, plus plain-language summaries and sanity checks against the actuated controller." },
      { q: "Why do you need fidelity?", a: "A tree that does not behave like the policy explains nothing about it. Fidelity on held-out decisions tells us how far the rules can be trusted as a description of the agent." },
      { q: "What are the limits of SHAP here?", a: "Features like queue and waiting time are correlated, and KernelSHAP samples combinations that may not occur on a real road, so attributions are approximate and best read together with the other methods." },
      { q: "How do the explanations improve trust?", a: "They show the agents react to the queues you would expect, give rules an engineer can check, and point out which change would alter a decision." },
    ],
  },
];

export const memberBySlug = (slug: string) => TEAM.find((m) => m.slug === slug);
export const memberIndex = (slug: string) => TEAM.findIndex((m) => m.slug === slug);
