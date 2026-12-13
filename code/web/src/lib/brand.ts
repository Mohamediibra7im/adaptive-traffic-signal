/** Shared brand facts for metadata, icons and Open Graph images. */
export const SITE = {
  name: "SignalMind",
  title: "SignalMind | Adaptive Traffic Signal Control",
  description:
    "Four reinforcement-learning agents (IDQN and MAPPO) run the traffic lights of a SUMO road network and explain every phase change with SHAP, decision rules and counterfactuals.",
  // Production URL: set NEXT_PUBLIC_SITE_URL, otherwise Vercel's production domain, otherwise local dev.
  url:
    process.env.NEXT_PUBLIC_SITE_URL ??
    (process.env.VERCEL_PROJECT_PRODUCTION_URL ? `https://${process.env.VERCEL_PROJECT_PRODUCTION_URL}` : "http://localhost:3100"),
  accent: "#f59e0b",
  bg: "#09090b",
};

/** Phosphor "TrafficSignal" (fill weight) path, 256 x 256 viewBox; same glyph as the nav logo. */
export const SIGNAL_PATH = "M216,144H200V80h16a8,8,0,0,0,0-16H200V40a16,16,0,0,0-16-16H72A16,16,0,0,0,56,40V64H40a8,8,0,0,0,0,16H56v64H40a8,8,0,0,0,0,16H56v56a16,16,0,0,0,16,16H184a16,16,0,0,0,16-16V160h16a8,8,0,0,0,0-16Zm-88-28a28,28,0,1,1,28-28A28,28,0,0,1,128,116Zm0,24a28,28,0,1,1-28,28A28,28,0,0,1,128,140Z";
