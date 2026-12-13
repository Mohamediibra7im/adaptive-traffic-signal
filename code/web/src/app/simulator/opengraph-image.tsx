import { loadOgData, OG_SIZE, renderOg } from "@/lib/og";

export const alt = "SignalMind traffic simulator: replay any controller on a 2x2 SUMO grid";
export const size = OG_SIZE;
export const contentType = "image/png";

export default async function Image() {
  const d = await loadOgData();
  return renderOg({
    eyebrow: "Traffic simulator",
    title: "Watch four agents run the junctions.",
    subtitle: "Pick a controller and a scenario, compare two side by side, and tap a junction to see why it switched.",
    stats: [
      { value: "4", label: "junction agents" },
      { value: "5", label: "controllers" },
      { value: "5 s", label: "per decision" },
    ],
    visual: { kind: "network", meta: d.meta, seed: 7 },
  });
}
