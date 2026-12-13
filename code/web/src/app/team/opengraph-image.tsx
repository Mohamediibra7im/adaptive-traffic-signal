import { loadOgData, OG_SIZE, renderOg } from "@/lib/og";

export const alt = "SignalMind system architecture and team";
export const size = OG_SIZE;
export const contentType = "image/png";

export default async function Image() {
  const d = await loadOgData();
  return renderOg({
    eyebrow: "System and team",
    title: "From SUMO to explained decisions.",
    subtitle: "Simulator, multi-agent environment, two RL algorithms, evaluation and XAI.",
    stats: [
      { value: "14 + 4", label: "state features" },
      { value: "4", label: "phase actions" },
      { value: "6", label: "team members" },
    ],
    visual: { kind: "network", meta: d.meta, seed: 2 },
  });
}
