/** The trained policies running in the browser, so the what-if lab works without the Python backend.
 *  Weights come from `python main.py export-web` (public/data/policies/*.json). This mirrors
 *  traffic_rl/xai/explain.py: policy_fn, the SHAP explanation of the chosen action, counterfactual and text. */
import type { Explanation } from "./types";

const PHASES = ["NS_through", "NS_left", "EW_through", "EW_left"];

interface Layer {
  in: number;
  out: number;
  w: Float32Array;
  b: Float32Array;
}
interface Policy {
  kind: "softmax" | "q";
  act: "tanh" | "relu";
  onehot: boolean;
  agents: string[];
  n_inputs: number;
  feature_names: string[];
  lane_capacity: number;
  wait_norm: number;
  nets: Record<string, Layer[]>;
  background: { data: number[][]; weights: number[] };
}

const f32 = (b64: string) => {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return new Float32Array(bytes.buffer);
};

const cache = new Map<string, Promise<Policy>>();

export function loadPolicy(method: string): Promise<Policy> {
  if (!cache.has(method)) {
    cache.set(
      method,
      fetch(`/data/policies/${encodeURIComponent(method)}.json`)
        .then((r) => {
          if (!r.ok) throw new Error(`no exported policy for ${method}; run python main.py export-web`);
          return r.json();
        })
        .then((p) => {
          for (const k of Object.keys(p.nets)) p.nets[k] = p.nets[k].map((l: { in: number; out: number; w: string; b: string }) => ({ ...l, w: f32(l.w), b: f32(l.b) }));
          return p as Policy;
        }),
    );
    cache.get(method)!.catch(() => cache.delete(method));
  }
  return cache.get(method)!;
}

/** Per-action scores for a FULL observation: probabilities (MAPPO) or Q-values (IDQN). */
export function scores(p: Policy, agent: string, obs: number[]): number[] {
  let h = obs.slice(0, p.n_inputs);
  if (p.onehot) h = h.concat(p.agents.map((a) => (a === agent ? 1 : 0)));
  const layers = p.nets[p.onehot ? "shared" : agent];
  layers.forEach((l, k) => {
    const o = new Array<number>(l.out);
    for (let i = 0; i < l.out; i++) {
      let s = l.b[i];
      const row = i * l.in;
      for (let j = 0; j < l.in; j++) s += l.w[row + j] * h[j];
      o[i] = k < layers.length - 1 ? (p.act === "tanh" ? Math.tanh(s) : Math.max(0, s)) : s;
    }
    h = o;
  });
  if (p.kind === "softmax") {
    const m = Math.max(...h);
    const e = h.map((v) => Math.exp(v - m));
    const z = e.reduce((a, b) => a + b, 0);
    return e.map((v) => v / z);
  }
  return h;
}

/** Monte Carlo Shapley values of the chosen action's score, against the same k-means background the
 *  backend's KernelExplainer uses. Seeded, so the same state always gives the same numbers. */
function shapley(p: Policy, agent: string, x: number[], action: number, perms = 256): number[] {
  const n = x.length;
  const phi = new Array<number>(n).fill(0);
  let seed = 7;
  const rnd = () => ((seed = (seed * 1664525 + 1013904223) >>> 0) / 4294967296);
  const cum: number[] = [];
  p.background.weights.reduce((a, w, i) => (cum[i] = a + w), 0);
  const total = cum[cum.length - 1];
  const idx = Array.from({ length: n }, (_, i) => i);
  for (let k = 0; k < perms; k++) {
    const r = rnd() * total;
    const z = p.background.data[Math.max(0, cum.findIndex((c) => c >= r))].slice();
    for (let i = n - 1; i > 0; i--) {
      const j = Math.floor(rnd() * (i + 1));
      [idx[i], idx[j]] = [idx[j], idx[i]];
    }
    let prev = scores(p, agent, z)[action];
    for (const j of idx) {
      z[j] = x[j];
      const cur = scores(p, agent, z)[action];
      phi[j] += cur - prev;
      prev = cur;
    }
  }
  return phi.map((v) => v / perms);
}

function describe(p: Policy, f: string, v: number) {
  if (f.startsWith("queue_")) return `${f.slice(6)} queue ≈ ${(v * p.lane_capacity).toFixed(0)} veh/lane`;
  if (f.startsWith("nbr_queue_")) return `${f.slice(10)} neighbour queue ≈ ${(v * p.lane_capacity).toFixed(0)} veh/lane`;
  if (f.startsWith("wait_")) return `${f.slice(5)} avg wait ≈ ${(v * p.wait_norm).toFixed(0)} s`;
  if (f === "elapsed_green") return `green running for ≈ ${(v * 60).toFixed(0)} s`;
  if (f === "can_switch") return v > 0.5 ? "minimum green satisfied" : "minimum green NOT yet satisfied";
  if (f.startsWith("phase_")) return `current phase ${v > 0.5 ? "is" : "is not"} ${f.slice(6)}`;
  return `${f}=${v.toFixed(2)}`;
}

function counterfactual(p: Policy, agent: string, x: number[], action: number) {
  type CF = { feature: string; from: number; to: number; delta: number; new_action: string; text?: string };
  let best = null as CF | null;
  for (let j = 0; j < p.feature_names.length; j++) {
    const nm = p.feature_names[j];
    if (!/^(queue_|wait_|nbr_queue_)/.test(nm)) continue;
    for (let s = 0; s <= 40; s++) {
      const v = s / 40;
      const x2 = x.slice();
      x2[j] = v;
      const sc = scores(p, agent, x2);
      const a = sc.indexOf(Math.max(...sc));
      if (a !== action && (!best || Math.abs(v - x[j]) < best.delta)) best = { feature: nm, from: x[j], to: v, delta: Math.abs(v - x[j]), new_action: PHASES[a] };
    }
  }
  if (best) {
    const b = best;
    b.text = `If ${describe(p, b.feature, b.from)} had instead been ${describe(p, b.feature, b.to).split("≈").pop()!.trim()}, the agent would have chosen ${b.new_action} instead of ${PHASES[action]}.`;
  }
  return best;
}

/** Same output as POST /api/explain. With shap=false only the scores are filled in (fast path for sliders). */
export async function explainOffline(method: string, agent: string, x: number[], withShap: boolean, phaseBefore?: number): Promise<Explanation> {
  const p = await loadPolicy(method);
  const sc = scores(p, agent, x);
  const action = sc.indexOf(Math.max(...sc));
  const base = { agent, action, action_name: PHASES[action], keep: false, scores: sc, shap: {}, text: "", counterfactual: null };
  if (!withShap) return base;
  const vals = shapley(p, agent, x, action);
  const names = p.feature_names;
  const order = vals.map((v, i) => i).sort((a, b) => vals[b] - vals[a]);
  const reasons = order.slice(0, 3).filter((i) => vals[i] > 0).map((i) => describe(p, names[i], x[i]));
  const against = order.slice(-2).reverse().filter((i) => vals[i] < 0).map((i) => describe(p, names[i], x[i]));
  const keep = phaseBefore !== undefined && action === phaseBefore;
  let text = `Intersection ${agent}: ${keep ? `KEEP ${PHASES[action]}` : `SWITCH to ${PHASES[action]}`}, mainly because ${(reasons.length ? reasons : ["no single dominant factor"]).join("; ")}`;
  if (against.length) text += `. Factors arguing against it: ${against.join("; ")}`;
  return { ...base, keep, shap: Object.fromEntries(names.map((n, i) => [n, vals[i]])), text: text + ".", counterfactual: counterfactual(p, agent, x, action) as Explanation["counterfactual"] };
}
