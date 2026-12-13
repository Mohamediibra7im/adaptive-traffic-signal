import type { Metadata } from "next";

export const metadata: Metadata = {
  title: "System and team",
  description: "Architecture of the SignalMind system, the Markov decision process each traffic-light agent solves, and who built each part.",
  alternates: { canonical: "/team" },
  openGraph: { type: "website", siteName: "SignalMind", locale: "en_US", title: "System and team | SignalMind", description: "Architecture of the SignalMind system, the Markov decision process each traffic-light agent solves, and who built each part.", url: "/team" },
  twitter: { card: "summary_large_image", title: "System and team | SignalMind", description: "Architecture of the SignalMind system, the Markov decision process each traffic-light agent solves, and who built each part." },
};

export default function Layout({ children }: LayoutProps<"/team">) {
  return children;
}
