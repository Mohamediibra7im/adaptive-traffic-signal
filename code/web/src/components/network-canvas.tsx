"use client";

import { useEffect, useRef } from "react";
import type { Frame, Meta } from "@/lib/types";

const CAR_LEN = 5.2; // slightly larger than real (4.6 m x 1.9 m) for legibility
const CAR_W = 2.3;
const JUNCTION_HALF = 7;

interface Props {
  meta: Meta;
  frames: Frame[];
  /** current simulation time in seconds, mutated by the player outside React renders */
  timeRef: React.RefObject<number>;
  selected?: string | null;
  onSelect?: (agent: string) => void;
  className?: string;
  label?: string;
}

function cssVar(name: string) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

/** Binary search: index of the last frame with t <= time. */
function frameIndex(frames: Frame[], time: number) {
  let lo = 0;
  let hi = frames.length - 1;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (frames[mid].t <= time) lo = mid;
    else hi = mid - 1;
  }
  return lo;
}

function lerpAngle(a: number, b: number, k: number) {
  const d = ((b - a + 540) % 360) - 180;
  return a + d * k;
}

export function NetworkCanvas({ meta, frames, timeRef, selected, onSelect, className, label }: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const wrapRef = useRef<HTMLDivElement>(null);
  const selectedRef = useRef(selected);
  selectedRef.current = selected;

  useEffect(() => {
    const canvas = canvasRef.current!;
    const wrap = wrapRef.current!;
    const ctx = canvas.getContext("2d")!;
    // Colours come from the CSS tokens on <html>. next-themes flips the .dark class after React renders,
    // so watch the class itself instead of trusting resolvedTheme timing.
    const readColors = () => {
      const dark = document.documentElement.classList.contains("dark");
      return {
        ground: cssVar("--ground"),
        road: cssVar("--road"),
        edge: cssVar("--road-edge"),
        accent: cssVar("--accent"),
        text: cssVar("--muted"),
        g: cssVar("--sig-green"),
        y: cssVar("--sig-amber"),
        r: cssVar("--sig-red"),
        car: dark ? "#d4d4d8" : "#f4f4f5",
        carStroke: dark ? "#09090b" : "#3f3f46",
      };
    };
    let colors = readColors();
    const themeWatch = new MutationObserver(() => (colors = readColors()));
    themeWatch.observe(document.documentElement, { attributes: true, attributeFilter: ["class", "style"] });
    // view = the four junctions plus ~95 m of each approach road (the full 150 m arms make vehicles too small)
    const jx = Object.values(meta.tls).map((t) => t.x);
    const jy = Object.values(meta.tls).map((t) => t.y);
    const VIEW = 95;
    const [x0, y0, x1, y1] = [Math.min(...jx) - VIEW, Math.min(...jy) - VIEW, Math.max(...jx) + VIEW, Math.max(...jy) + VIEW];
    const pad = 0;
    let W = 0, H = 0, scale = 1, ox = 0, oy = 0;

    const resize = () => {
      const r = wrap.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      W = r.width;
      H = r.height;
      canvas.width = W * dpr;
      canvas.height = H * dpr;
      canvas.style.width = `${W}px`;
      canvas.style.height = `${H}px`;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      scale = Math.min(W / (x1 - x0 + 2 * pad), H / (y1 - y0 + 2 * pad));
      ox = (W - (x1 - x0) * scale) / 2;
      oy = (H - (y1 - y0) * scale) / 2;
    };
    const px = (x: number) => ox + (x - x0) * scale;
    const py = (y: number) => oy + (y1 - y) * scale; // SUMO y points up

    // lane pairs on the same edge, to draw lane dividers and the median
    const byEdge = new Map<string, Meta["lanes"]>();
    meta.lanes.forEach((l) => byEdge.set(l.edge, [...(byEdge.get(l.edge) ?? []), l]));
    const laneLinks = new Map<string, { tls: string; idx: number }>();
    Object.entries(meta.tls).forEach(([id, t]) =>
      Object.entries(t.lane_links).forEach(([lane, idxs]) => laneLinks.set(lane, { tls: id, idx: idxs[idxs.length - 1] })),
    );

    const drawStatic = () => {
      ctx.fillStyle = colors.ground;
      ctx.fillRect(0, 0, W, H);
      ctx.lineCap = "butt";
      for (const l of meta.lanes) {
        ctx.strokeStyle = colors.road;
        ctx.lineWidth = l.width * scale + 0.6;
        ctx.beginPath();
        l.shape.forEach(([x, y], i) => (i ? ctx.lineTo(px(x), py(y)) : ctx.moveTo(px(x), py(y))));
        ctx.stroke();
      }
      for (const t of Object.values(meta.tls)) {
        ctx.fillStyle = colors.road;
        ctx.fillRect(px(t.x - JUNCTION_HALF), py(t.y + JUNCTION_HALF), 2 * JUNCTION_HALF * scale, 2 * JUNCTION_HALF * scale);
      }
      // markings
      for (const lanes of byEdge.values()) {
        if (lanes.length < 2) continue;
        const [a, b] = lanes; // lane 0 (outer), lane 1 (inner)
        const dx = (a.shape[0][0] - b.shape[0][0]) / 2;
        const dy = (a.shape[0][1] - b.shape[0][1]) / 2;
        ctx.lineWidth = Math.max(1, 0.15 * scale);
        ctx.setLineDash([3 * scale, 3 * scale]);
        ctx.strokeStyle = "rgba(255,255,255,0.55)";
        ctx.beginPath();
        b.shape.forEach(([x, y], i) => (i ? ctx.lineTo(px(x + dx), py(y + dy)) : ctx.moveTo(px(x + dx), py(y + dy))));
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.strokeStyle = "rgba(250,204,21,0.55)";
        ctx.beginPath();
        b.shape.forEach(([x, y], i) => (i ? ctx.lineTo(px(x - dx), py(y - dy)) : ctx.moveTo(px(x - dx), py(y - dy))));
        ctx.stroke();
      }
    };

    const draw = () => {
      if (!W) return;
      drawStatic();
      if (!frames.length) return;
      const time = timeRef.current ?? 0;
      const i = frameIndex(frames, time);
      const f0 = frames[i];
      const f1 = frames[Math.min(i + 1, frames.length - 1)];
      const k = f1.t > f0.t ? Math.min(Math.max((time - f0.t) / (f1.t - f0.t), 0), 1) : 0;

      // signal heads at the stop line of every controlled lane
      for (const l of meta.lanes) {
        const link = laneLinks.get(l.id);
        if (!link) continue;
        const ch = f0.lights[link.tls]?.state[link.idx] ?? "r";
        const color = ch === "G" || ch === "g" ? colors.g : ch === "y" || ch === "Y" ? colors.y : colors.r;
        const [xa, ya] = l.shape[l.shape.length - 2];
        const [xb, yb] = l.shape[l.shape.length - 1];
        const ang = Math.atan2(-(yb - ya), xb - xa);
        ctx.save();
        ctx.translate(px(xb), py(yb));
        ctx.rotate(ang);
        ctx.fillStyle = color;
        ctx.fillRect(-1.2 * scale, (-l.width / 2) * scale, 1.2 * scale, l.width * scale);
        ctx.restore();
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
        ctx.save();
        ctx.translate(px(x), py(y));
        ctx.rotate((a * Math.PI) / 180);
        ctx.fillStyle = v[5] ? colors.r : v[4] ? colors.accent : colors.car;
        ctx.strokeStyle = colors.carStroke;
        ctx.lineWidth = 0.6;
        const w = CAR_W * scale;
        const h = CAR_LEN * scale;
        ctx.beginPath();
        ctx.roundRect(-w / 2, 0, w, h, Math.min(2, w / 3));
        ctx.fill();
        ctx.stroke();
        ctx.restore();
      }

      // junction labels and selection ring
      ctx.font = `600 ${Math.max(10, 3.6 * scale)}px var(--font-geist-mono), ui-monospace, monospace`;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      for (const [id, t] of Object.entries(meta.tls)) {
        const sel = selectedRef.current === id;
        if (sel) {
          ctx.strokeStyle = colors.accent;
          ctx.lineWidth = 2;
          ctx.beginPath();
          ctx.arc(px(t.x), py(t.y), 13 * scale, 0, Math.PI * 2);
          ctx.stroke();
        }
        ctx.fillStyle = sel ? colors.accent : colors.text;
        ctx.fillText(`J${id}`, px(t.x + 14), py(t.y + 14));
      }
    };

    let raf = 0;
    const loop = () => {
      draw();
      raf = requestAnimationFrame(loop);
    };
    const ro = new ResizeObserver(resize);
    ro.observe(wrap);
    resize();
    loop();

    const onClick = (e: MouseEvent) => {
      if (!onSelect) return;
      const r = canvas.getBoundingClientRect();
      const mx = e.clientX - r.left;
      const my = e.clientY - r.top;
      let best: string | null = null;
      let bd = 30 * scale;
      for (const [id, t] of Object.entries(meta.tls)) {
        const d = Math.hypot(px(t.x) - mx, py(t.y) - my);
        if (d < bd) {
          bd = d;
          best = id;
        }
      }
      if (best) onSelect(best);
    };
    canvas.addEventListener("click", onClick);
    return () => {
      cancelAnimationFrame(raf);
      ro.disconnect();
      themeWatch.disconnect();
      canvas.removeEventListener("click", onClick);
    };
  }, [meta, frames, timeRef, onSelect]);

  return (
    <div ref={wrapRef} className={className ?? "relative aspect-square w-full"}>
      <canvas ref={canvasRef} className="absolute inset-0 cursor-pointer rounded-xl" aria-label="Animated map of the 2x2 traffic network" role="img" />
      {label && (
        <span className="absolute left-3 top-3 rounded-full border border-border bg-surface/90 px-2.5 py-1 text-xs font-medium backdrop-blur">{label}</span>
      )}
    </div>
  );
}
