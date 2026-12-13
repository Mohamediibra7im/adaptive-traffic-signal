export type Dir = "N" | "S" | "E" | "W";

export interface Meta {
  bbox: [number, number, number, number];
  lanes: { id: string; edge: string; shape: [number, number][]; width: number }[];
  tls: Record<string, { x: number; y: number; lane_links: Record<string, number[]> }>;
  agents: string[];
  approaches: Record<string, { lanes: Record<Dir, string[]>; nbr: Record<Dir, string | null> }>;
  phases: string[];
  feature_names: string[];
  scenarios: string[];
  methods: string[];
}

export interface Light {
  phase: number;
  phase_name: string;
  yellow: boolean;
  state: string;
  queue: Record<Dir, number>;
}

/** [id, x, y, heading deg, stopped 0/1, broken-down 0/1] */
export type Vehicle = [number, number, number, number, number, number];

export interface Frame {
  t: number;
  lights: Record<string, Light>;
  vehicles: Vehicle[];
}

export interface Counterfactual {
  feature: string;
  from: number;
  to: number;
  new_action: string;
  text: string;
}

export interface Explanation {
  agent: string;
  action: number;
  action_name: string;
  keep: boolean;
  scores: number[];
  shap: Record<string, number>;
  text: string;
  counterfactual: Counterfactual | null;
}

export interface Decision {
  t: number;
  agent: string;
  action: number;
  phase_before: number;
  obs: number[];
  scores?: number[];
  explanation?: Explanation;
}

export interface Metrics {
  scenario: string;
  seed: number;
  avg_waiting_time: number;
  avg_travel_time: number;
  avg_time_loss: number;
  throughput: number;
  avg_queue: number;
  cumulative_reward: number;
  switches_per_hour: number;
}

export interface SimResult {
  method: string;
  scenario: string;
  seed: number;
  seconds: number;
  frames: Frame[];
  decisions: Decision[];
  series: { t: number; stopped: number; mean_wait: number }[];
  metrics: Metrics;
}

export interface EvalRow extends Metrics {
  method: string;
  ms_per_decision: number;
}

export interface TrainRow {
  episode: number;
  scenario: string;
  cumulative_reward: number;
  avg_waiting_time: number;
  avg_travel_time: number;
  throughput: number;
}

export interface XaiMethodReport {
  top_features: Record<string, number>;
  surrogate_fidelity: number;
  fidelity_by_depth: Record<string, number>;
  agreement_with_actuated: number;
  flip_analysis: Record<string, { decisions: number; switch_requests: number; quick_flips: number }>;
  examples: (Explanation & { t: number; scenario: string; actuated_action: string })[];
}

export interface Results {
  eval?: EvalRow[];
  summary?: EvalRow[];
  training?: Record<string, TrainRow[]>;
  convergence?: Record<string, { episodes_to_converge: number; final_avg_wait: number; first10_avg_wait: number; last10_reward_std: number; training_time_min: number }>;
  xai?: Record<string, XaiMethodReport>;
  rules?: Record<string, string>;
  shap_global?: Record<string, Record<string, number>>;
}
