"use client";

import { motion } from "motion/react";
import { FEATURE_LABEL } from "@/lib/format";

/** Horizontal diverging bars: green pushes towards the chosen action, red against it. */
export function ShapBars({ shap, top = 7, values }: { shap: Record<string, number>; top?: number; values?: Record<string, number> }) {
  const items = Object.entries(shap)
    .filter(([, v]) => Math.abs(v) > 1e-6)
    .sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]))
    .slice(0, top);
  // zero line sits where the data needs it: at the left edge when every value is positive, otherwise in proportion
  const pos = Math.max(0, ...items.map(([, v]) => v));
  const neg = Math.max(0, ...items.map(([, v]) => -v));
  const span = pos + neg || 1e-6;
  const zero = (neg / span) * 100;
  if (!items.length) return <p className="text-sm text-muted">No feature had a measurable effect.</p>;
  return (
    <ul className="flex flex-col gap-2">
      {items.map(([k, v], i) => (
        <li key={k} className="grid grid-cols-[minmax(0,8rem)_1fr_3.25rem] items-center gap-3 text-xs">
          <span className="truncate text-muted" title={k}>
            {FEATURE_LABEL(k)}
            {values?.[k] != null && <span className="ml-1 font-mono text-faint">{values[k].toFixed(2)}</span>}
          </span>
          <div className="relative h-5">
            <div className="absolute inset-y-0 w-px bg-border" style={{ left: `${zero}%` }} />
            <motion.div
              initial={{ scaleX: 0 }}
              animate={{ scaleX: 1 }}
              transition={{ delay: i * 0.04, duration: 0.4, ease: [0.16, 1, 0.3, 1] }}
              className="absolute inset-y-0.5 rounded-[4px]"
              style={{
                width: `${(Math.abs(v) / span) * 100}%`,
                left: v >= 0 ? `${zero}%` : undefined,
                right: v < 0 ? `${100 - zero}%` : undefined,
                transformOrigin: v >= 0 ? "left" : "right",
                background: v >= 0 ? "var(--sig-green)" : "var(--sig-red)",
                opacity: 0.85,
              }}
            />
          </div>
          <span className="text-right font-mono tabular-nums text-faint">
            {v >= 0 ? "+" : "−"}
            {Math.abs(v) < 0.01 ? Math.abs(v).toExponential(0) : Math.abs(v).toFixed(2)}
          </span>
        </li>
      ))}
    </ul>
  );
}
