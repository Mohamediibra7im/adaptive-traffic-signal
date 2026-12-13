import { loadOgData, methodColor, OG_SIZE, renderOg } from "@/lib/og";

export const alt = "SignalMind experimental results: average waiting time per controller";
export const size = OG_SIZE;
export const contentType = "image/png";

export default async function Image() {
  const d = await loadOgData();
  const hasData = d.waits.length > 0;
  return renderOg({
    eyebrow: "Experimental results",
    title: "Five controllers, four scenarios.",
    subtitle: "Waiting time, travel time, throughput, convergence and decision speed, measured in SUMO.",
    stats: hasData
      ? [
          { value: `${d.waits[0].wait.toFixed(1)} s`, label: `best average wait (${d.waits[0].method})` },
          ...(d.improvement != null ? [{ value: `${d.improvement > 0 ? "-" : "+"}${Math.abs(d.improvement).toFixed(0)}%`, label: "best RL vs fixed-time" }] : []),
        ]
      : [{ value: "3", label: "seeds per scenario" }, { value: "60 min", label: "per evaluation run" }],
    visual: hasData
      ? { kind: "bars", caption: "Average waiting time per vehicle", unit: " s", rows: d.waits.map((w) => ({ label: w.method, value: w.wait, color: methodColor(w.method) })) }
      : { kind: "network", meta: d.meta, seed: 11 },
  });
}
