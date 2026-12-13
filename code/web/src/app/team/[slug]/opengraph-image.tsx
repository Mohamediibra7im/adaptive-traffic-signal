import { loadOgData, OG_SIZE, renderOg } from "@/lib/og";
import { TEAM, memberBySlug } from "@/lib/team";

export const alt = "SignalMind team member: their part of the traffic-signal RL system";
export const size = OG_SIZE;
export const contentType = "image/png";

export function generateStaticParams() {
  return TEAM.map((m) => ({ slug: m.slug }));
}

export default async function Image({ params }: { params: Promise<{ slug: string }> }) {
  const m = memberBySlug((await params).slug) ?? TEAM[0];
  const d = await loadOgData();
  return renderOg({
    eyebrow: `Team member ${TEAM.indexOf(m) + 1} of ${TEAM.length}`,
    title: m.role,
    subtitle: m.tags.join(", "),
    stats: [
      { value: String(m.built.length), label: "components built" },
      { value: String(m.rubric.length), label: "criteria covered" },
      { value: String(m.questions.length), label: "practice questions" },
    ],
    visual: { kind: "network", meta: d.meta, seed: 20 + TEAM.indexOf(m) },
  });
}
