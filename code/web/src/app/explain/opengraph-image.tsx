import { loadOgData, OG_SIZE, renderOg } from "@/lib/og";
import { FEATURE_LABEL } from "@/lib/format";

export const alt = "SignalMind explainability: SHAP feature importance of the MAPPO traffic-light policy";
export const size = OG_SIZE;
export const contentType = "image/png";

export default async function Image() {
  const d = await loadOgData();
  return renderOg({
    eyebrow: "Explainable decisions",
    title: "Why did the light turn green?",
    subtitle: "SHAP attributions, a decision-tree surrogate and counterfactuals on real logged decisions.",
    stats: [
      { value: "3", label: "XAI methods" },
      { value: "2", label: "policies explained" },
    ],
    visual: d.shap.length
      ? { kind: "bars", caption: "What MAPPO looks at (mean |SHAP|)", unit: "", rows: d.shap.map(([f, v]) => ({ label: FEATURE_LABEL(f), value: v, color: "#f59e0b" })) }
      : { kind: "network", meta: d.meta, seed: 5 },
  });
}
