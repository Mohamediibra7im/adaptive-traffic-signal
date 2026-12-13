import type { MetadataRoute } from "next";
import { SITE } from "@/lib/brand";
import { TEAM } from "@/lib/team";

const ROUTES: { path: string; priority: number }[] = [
  { path: "", priority: 1 },
  { path: "/simulator", priority: 0.9 },
  { path: "/results", priority: 0.8 },
  { path: "/explain", priority: 0.8 },
  { path: "/team", priority: 0.6 },
  ...TEAM.map((m) => ({ path: `/team/${m.slug}`, priority: 0.5 })),
];

export default function sitemap(): MetadataRoute.Sitemap {
  return ROUTES.map((r) => ({ url: `${SITE.url}${r.path}`, changeFrequency: "monthly", priority: r.priority }));
}
