import type { Metadata } from "next";

export const metadata: Metadata = {
  title: "Experimental results",
  description: "Waiting time, travel time, throughput, convergence and decision speed of five traffic-signal controllers over four scenarios and three seeds.",
  alternates: { canonical: "/results" },
  openGraph: { type: "website", siteName: "SignalMind", locale: "en_US", title: "Experimental results | SignalMind", description: "Waiting time, travel time, throughput, convergence and decision speed of five traffic-signal controllers over four scenarios and three seeds.", url: "/results" },
  twitter: { card: "summary_large_image", title: "Experimental results | SignalMind", description: "Waiting time, travel time, throughput, convergence and decision speed of five traffic-signal controllers over four scenarios and three seeds." },
};

export default function Layout({ children }: LayoutProps<"/results">) {
  return children;
}
