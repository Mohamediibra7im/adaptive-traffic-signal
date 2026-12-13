export const METHOD_COLORS: Record<string, string> = {
  "Fixed-time": "var(--m-fixed)",
  Actuated: "var(--m-actuated)",
  IDQN: "var(--m-idqn)",
  "MAPPO-noComm": "var(--m-nocomm)",
  MAPPO: "var(--m-mappo)",
};

export const METHOD_BLURB: Record<string, string> = {
  "Fixed-time": "Pre-timed plan, constant green per phase",
  Actuated: "Extends green while vehicles queue",
  IDQN: "Independent Deep Q-Network per intersection",
  "MAPPO-noComm": "Shared PPO policy, no neighbour info",
  MAPPO: "Shared PPO policy + neighbour queues + central critic",
};

export const SCENARIO_LABEL: Record<string, string> = {
  off_peak: "Off-peak",
  peak: "Morning peak",
  surge: "Random surge",
  incident: "Lane incident",
};

export const SCENARIO_BLURB: Record<string, string> = {
  off_peak: "Light, balanced demand on all eight entries.",
  peak: "North-south commuter flow doubles mid-episode.",
  surge: "Two random entries receive a sudden burst.",
  incident: "A broken-down car blocks a lane between J1 and J2.",
};

export const PHASE_LABEL: Record<string, string> = {
  NS_through: "N-S through",
  NS_left: "N-S left",
  EW_through: "E-W through",
  EW_left: "E-W left",
};

export const FEATURE_LABEL = (f: string) =>
  f
    .replace("phase_", "phase ")
    .replace("nbr_queue_", "neighbour queue ")
    .replace("queue_", "queue ")
    .replace("wait_", "wait ")
    .replace("_", " ");

export const fmt = (v: number | null | undefined, d = 1) =>
  v == null || Number.isNaN(v) ? "-" : v.toLocaleString(undefined, { maximumFractionDigits: d, minimumFractionDigits: d });

export const mmss = (t: number) => `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, "0")}`;

export function cx(...c: (string | false | null | undefined)[]) {
  return c.filter(Boolean).join(" ");
}
