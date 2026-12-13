import type { Metadata } from "next";

export const metadata: Metadata = {
  title: "Explainable decisions",
  description: "SHAP attributions, a decision-tree surrogate and counterfactual what-if analysis that explain the traffic-light decisions of the IDQN and MAPPO agents.",
  alternates: { canonical: "/explain" },
  openGraph: { type: "website", siteName: "SignalMind", locale: "en_US", title: "Explainable decisions | SignalMind", description: "SHAP attributions, a decision-tree surrogate and counterfactual what-if analysis that explain the traffic-light decisions of the IDQN and MAPPO agents.", url: "/explain" },
  twitter: { card: "summary_large_image", title: "Explainable decisions | SignalMind", description: "SHAP attributions, a decision-tree surrogate and counterfactual what-if analysis that explain the traffic-light decisions of the IDQN and MAPPO agents." },
};

export default function Layout({ children }: LayoutProps<"/explain">) {
  return children;
}
