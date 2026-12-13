import type { Metadata } from "next";

export const metadata: Metadata = {
  title: "Traffic simulator",
  description: "Replay Fixed-time, Actuated, IDQN and MAPPO controllers on a 2x2 SUMO grid in four scenarios, compare two side by side and read why each junction switched.",
  alternates: { canonical: "/simulator" },
  openGraph: { type: "website", siteName: "SignalMind", locale: "en_US", title: "Traffic simulator | SignalMind", description: "Replay Fixed-time, Actuated, IDQN and MAPPO controllers on a 2x2 SUMO grid in four scenarios, compare two side by side and read why each junction switched.", url: "/simulator" },
  twitter: { card: "summary_large_image", title: "Traffic simulator | SignalMind", description: "Replay Fixed-time, Actuated, IDQN and MAPPO controllers on a 2x2 SUMO grid in four scenarios, compare two side by side and read why each junction switched." },
};

export default function Layout({ children }: LayoutProps<"/simulator">) {
  return children;
}
