import { loadOgData, OG_SIZE, renderOg } from "@/lib/og";

export const alt = "SignalMind: four reinforcement-learning agents running the traffic lights of a SUMO road network";
export const size = OG_SIZE;
export const contentType = "image/png";

export default async function Image() {
  const d = await loadOgData();
  return renderOg({
    eyebrow: "Multi-agent reinforcement learning",
    title: "Traffic lights that learn from the queue.",
    subtitle: "IDQN and MAPPO agents control a SUMO road network and explain every phase change.",
    stats: [
      d.improvement != null
        ? { value: `${d.improvement > 0 ? "-" : "+"}${Math.abs(d.improvement).toFixed(0)}%`, label: `waiting vs fixed-time (${d.bestRL!.method})` }
        : { value: "4", label: "cooperating agents" },
      { value: "5", label: "controllers compared" },
      { value: "4", label: "traffic scenarios" },
    ],
    visual: { kind: "network", meta: d.meta, seed: 3 },
  });
}
