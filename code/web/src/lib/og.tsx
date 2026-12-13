import { readFile } from "node:fs/promises";
import { join } from "node:path";
import { ImageResponse } from "next/og";
import { SIGNAL_PATH, SITE } from "./brand";
import type { Meta, Results } from "./types";

/* Open Graph images are generated from the project's own data at build time:
   the junction layout comes from meta.json and the numbers from results.json, so every
   re-export of the experiments (python main.py export-web) refreshes the share cards on the next build. */

export const OG_SIZE = { width: 1200, height: 630 };

const C = {
  bg: "#09090b",
  surface: "#121214",
  border: "#2a2a30",
  text: "#fafafa",
  muted: "#a1a1aa",
  faint: "#71717a",
  accent: SITE.accent,
  road: "#2e2e33",
  ground: "#151518",
  green: "#16a34a",
  red: "#dc2626",
};
const METHOD: Record<string, string> = {
  "Fixed-time": "#71717a",
  Actuated: "#0ea5e9",
  IDQN: "#6366f1",
  "MAPPO-noComm": "#c026d3",
  MAPPO: "#10b981",
};

async function readJSON<T>(file: string): Promise<T | null> {
  try {
    return JSON.parse(await readFile(join(process.cwd(), "public/data", file), "utf8")) as T;
  } catch {
    return null;
  }
}

export async function loadOgData() {
  const [meta, results] = await Promise.all([readJSON<Meta>("meta.json"), readJSON<Results>("results.json")]);
  // mean waiting time per controller over every scenario and seed
  const byMethod: Record<string, number[]> = {};
  for (const r of results?.summary ?? []) {
    const m = r.method as string;
    (byMethod[m] ??= []).push(Number(r.avg_waiting_time));
  }
  const waits = Object.entries(byMethod)
    .map(([method, v]) => ({ method, wait: v.reduce((a, b) => a + b, 0) / v.length }))
    .sort((a, b) => a.wait - b.wait);
  const fixed = waits.find((w) => w.method === "Fixed-time")?.wait;
  const bestRL = waits.find((w) => ["MAPPO", "IDQN", "MAPPO-noComm"].includes(w.method));
  const improvement = fixed && bestRL ? ((fixed - bestRL.wait) / fixed) * 100 : null;
  const shap = Object.entries(results?.shap_global?.MAPPO ?? {})
    .sort((a, b) => b[1] - a[1])
    .slice(0, 5);
  return { meta, waits, bestRL, improvement, shap };
}

type Visual =
  | { kind: "network"; meta: Meta | null; seed?: number }
  | { kind: "bars"; rows: { label: string; value: number; color: string }[]; unit: string; caption: string };

export interface OgProps {
  eyebrow: string;
  title: string;
  subtitle: string;
  stats: { value: string; label: string }[];
  visual: Visual;
}

function Logo() {
  return (
    <div style={{ display: "flex", alignItems: "center", gap: 14 }}>
      <div style={{ display: "flex", width: 46, height: 46, borderRadius: 12, background: C.accent, alignItems: "center", justifyContent: "center" }}>
        <svg width="28" height="28" viewBox="0 0 256 256">
          <path d={SIGNAL_PATH} fill="#18181b" />
        </svg>
      </div>
      <span style={{ fontSize: 26, color: C.text, letterSpacing: -0.5 }}>{SITE.name}</span>
    </div>
  );
}

/** The real 2x2 grid: junction positions from meta.json, queues of cars on a few approaches. */
function Network({ meta, seed = 1 }: { meta: Meta | null; seed?: number }) {
  const S = 470;
  const pts = meta ? Object.values(meta.tls) : [{ x: 300, y: 600 }, { x: 450, y: 600 }, { x: 300, y: 450 }, { x: 450, y: 450 }];
  const xs = pts.map((p) => p.x);
  const ys = pts.map((p) => p.y);
  const pad = 95;
  const [x0, x1, y0, y1] = [Math.min(...xs) - pad, Math.max(...xs) + pad, Math.min(...ys) - pad, Math.max(...ys) + pad];
  const k = S / Math.max(x1 - x0, y1 - y0);
  const px = (x: number) => (x - x0) * k;
  const py = (y: number) => (y1 - y) * k;
  const cols = [...new Set(xs)].map(px);
  const rows = [...new Set(ys)].map(py);
  const road = 30;
  // deterministic pseudo-random queue lengths so each page gets its own traffic picture
  let s = seed * 9301 + 49297;
  const rnd = () => ((s = (s * 9301 + 49297) % 233280) / 233280);
  const cars: { x: number; y: number; w: number; h: number; stopped: boolean }[] = [];
  cols.forEach((cx) =>
    rows.forEach((cy) => {
      const nNS = Math.floor(rnd() * 5);
      for (let i = 0; i < nNS; i++) cars.push({ x: cx + 3, y: cy + road / 2 + 8 + i * 16, w: 9, h: 12, stopped: true });
      const nEW = Math.floor(rnd() * 4);
      for (let i = 0; i < nEW; i++) cars.push({ x: cx - road / 2 - 20 - i * 16, y: cy - 12, w: 12, h: 9, stopped: true });
    }),
  );
  for (let i = 0; i < 7; i++) {
    const vertical = rnd() > 0.5;
    const lane = vertical ? cols[Math.floor(rnd() * cols.length)] - 12 : rows[Math.floor(rnd() * rows.length)] + 3;
    const along = 20 + rnd() * (S - 40);
    cars.push(vertical ? { x: lane, y: along, w: 9, h: 12, stopped: false } : { x: along, y: lane, w: 12, h: 9, stopped: false });
  }
  return (
    <svg width={S} height={S} viewBox={`0 0 ${S} ${S}`}>
      <rect width={S} height={S} rx="22" fill={C.ground} />
      {cols.map((cx, i) => (
        <rect key={`v${i}`} x={cx - road / 2} y={0} width={road} height={S} fill={C.road} />
      ))}
      {rows.map((cy, i) => (
        <rect key={`h${i}`} x={0} y={cy - road / 2} width={S} height={road} fill={C.road} />
      ))}
      {cols.map((cx, i) => (
        <line key={`vm${i}`} x1={cx} y1={0} x2={cx} y2={S} stroke={C.accent} strokeOpacity="0.55" strokeWidth="1.5" />
      ))}
      {rows.map((cy, i) => (
        <line key={`hm${i}`} x1={0} y1={cy} x2={S} y2={cy} stroke={C.accent} strokeOpacity="0.55" strokeWidth="1.5" />
      ))}
      {cars.map((c, i) => (
        <rect key={`c${i}`} x={c.x} y={c.y} width={c.w} height={c.h} rx="2.5" fill={c.stopped ? C.accent : "#d4d4d8"} />
      ))}
      {cols.map((cx, i) =>
        rows.map((cy, j) => {
          const nsGreen = (i + j + seed) % 2 === 0;
          return (
            <g key={`j${i}${j}`}>
              <rect x={cx - road / 2} y={cy - road / 2} width={road} height={road} fill="#3a3a40" />
              <rect x={cx - road / 2} y={cy - road / 2 - 4} width={road} height={4} fill={nsGreen ? C.green : C.red} />
              <rect x={cx - road / 2} y={cy + road / 2} width={road} height={4} fill={nsGreen ? C.green : C.red} />
              <rect x={cx - road / 2 - 4} y={cy - road / 2} width={4} height={road} fill={nsGreen ? C.red : C.green} />
              <rect x={cx + road / 2} y={cy - road / 2} width={4} height={road} fill={nsGreen ? C.red : C.green} />
            </g>
          );
        }),
      )}
    </svg>
  );
}

function Bars({ rows, unit, caption }: { rows: { label: string; value: number; color: string }[]; unit: string; caption: string }) {
  const max = Math.max(...rows.map((r) => r.value), 1e-9);
  return (
    <div style={{ display: "flex", flexDirection: "column", width: 470, height: 470, borderRadius: 22, background: C.surface, border: `1px solid ${C.border}`, padding: 34, justifyContent: "center", gap: 22 }}>
      <span style={{ fontSize: 20, color: C.muted }}>{caption}</span>
      {rows.map((r) => (
        <div key={r.label} style={{ display: "flex", flexDirection: "column", gap: 8 }}>
          <div style={{ display: "flex", justifyContent: "space-between", fontSize: 21 }}>
            <span style={{ color: C.text }}>{r.label}</span>
            <span style={{ color: C.muted }}>
              {r.value.toFixed(r.value < 1 ? 3 : 1)}
              {unit}
            </span>
          </div>
          <div style={{ display: "flex", height: 14, width: `${Math.max(4, (r.value / max) * 100)}%`, borderRadius: 7, background: r.color }} />
        </div>
      ))}
    </div>
  );
}

export function renderOg({ eyebrow, title, subtitle, stats, visual }: OgProps) {
  return new ImageResponse(
    (
      <div style={{ display: "flex", width: "100%", height: "100%", background: C.bg, padding: 64, gap: 56, fontFamily: "Geist" }}>
        {/* soft amber light from the top-left, tinted to the background */}
        <div style={{ position: "absolute", left: -220, top: -260, width: 760, height: 760, borderRadius: 760, background: "radial-gradient(circle, rgba(245,158,11,0.16), rgba(9,9,11,0) 68%)", display: "flex" }} />
        <div style={{ display: "flex", flexDirection: "column", flex: 1, justifyContent: "space-between" }}>
          <div style={{ display: "flex", flexDirection: "column", gap: 34 }}>
            <Logo />
            <div style={{ display: "flex", flexDirection: "column", gap: 18 }}>
              <span style={{ fontSize: 22, color: C.accent }}>{eyebrow}</span>
              <span style={{ fontSize: title.length > 30 ? 54 : 64, lineHeight: 1.04, color: C.text, letterSpacing: -2 }}>{title}</span>
              <span style={{ fontSize: 25, lineHeight: 1.4, color: C.muted, maxWidth: 560 }}>{subtitle}</span>
            </div>
          </div>
          <div style={{ display: "flex", gap: 40 }}>
            {stats.map((s) => (
              <div key={s.label} style={{ display: "flex", flexDirection: "column", gap: 4 }}>
                <span style={{ fontSize: 40, color: C.text, letterSpacing: -1 }}>{s.value}</span>
                <span style={{ fontSize: 18, color: C.faint }}>{s.label}</span>
              </div>
            ))}
          </div>
        </div>
        <div style={{ display: "flex", alignItems: "center" }}>
          {visual.kind === "network" ? <Network meta={visual.meta} seed={visual.seed} /> : <Bars rows={visual.rows} unit={visual.unit} caption={visual.caption} />}
        </div>
      </div>
    ),
    OG_SIZE,
  );
}

export const methodColor = (m: string) => METHOD[m] ?? C.muted;
