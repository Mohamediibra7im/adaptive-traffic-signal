import type { Explanation, Meta, Results, SimResult } from "./types";

/** Python backend (python main.py serve). When it is not running the site falls back to the
 *  static JSON exported into /public/data by `python main.py export-web`. */
// Set NEXT_PUBLIC_API_URL to a deployed backend. Without it, only local development probes localhost:8000;
// a deployed site then goes straight to offline replay instead of making a request that cannot succeed.
export const API = process.env.NEXT_PUBLIC_API_URL ?? (process.env.NODE_ENV === "development" ? "http://localhost:8000" : "");

let backendPromise: Promise<boolean> | null = null;

export function backendAvailable(): Promise<boolean> {
  if (!API) return Promise.resolve(false);
  if (!backendPromise) {
    backendPromise = fetch(`${API}/api/health`, { signal: AbortSignal.timeout(1500) })
      .then((r) => r.ok)
      .catch(() => false);
  }
  return backendPromise;
}

async function getJSON<T>(url: string, init?: RequestInit): Promise<T> {
  const r = await fetch(url, init);
  if (!r.ok) throw new Error(`${r.status} ${r.statusText} for ${url}`);
  return r.json() as Promise<T>;
}

export async function loadMeta(): Promise<Meta> {
  return (await backendAvailable()) ? getJSON(`${API}/api/meta`) : getJSON("/data/meta.json");
}

export async function loadResults(): Promise<Results> {
  return (await backendAvailable()) ? getJSON(`${API}/api/results`) : getJSON("/data/results.json");
}

export interface SimParams {
  method: string;
  scenario: string;
  seed: number;
  seconds: number;
}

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

export async function explain(method: string, agent: string, obs: number[], shap: boolean, phase_before?: number, live = true) {
  // offline (or deployed without a backend): run the exported policy in the browser
  if (!live) return (await import("./policy")).explainOffline(method, agent, obs, shap, phase_before);
  return getJSON<Explanation>(`${API}/api/explain`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ method, agent, obs, shap, phase_before }),
  });
}

export function figureUrl(name: string, live: boolean) {
  return live ? `${API}/api/xai/${name}` : `/data/figures/${name}`;
}
