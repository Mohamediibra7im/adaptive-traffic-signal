import { ArrowUpRight, Cpu } from "@phosphor-icons/react/dist/ssr";
import Link from "next/link";
import { TexText } from "@/components/tex";
import { TEAM } from "@/lib/team";
import { MEMBER_ICON } from "./icons";
import { MotionItem, StaggerGrid } from "./motion";
import { Pipeline } from "./pipeline";
import { viewableFiles } from "@/lib/source";


const MDP = [
  ["State", "Current green phase (one-hot), minimum-green flag, elapsed green, queue per approach (N, S, E, W), mean waiting time per approach. MAPPO also receives each neighbour's queue (communication)."],
  ["Action", "Which of the 4 green phases to serve next: N-S through, N-S left, E-W through, E-W left. Keeping the current phase = extend; any other = switch through a 3 s yellow."],
  ["Reward", String.raw`$r_i = -\frac{1}{10}\big(n^{\text{halted}}_i + \frac{w_i}{100}\big)$ where $n^{\text{halted}}_i$ is the number of halted vehicles and $w_i$ their total waiting seconds. Switching is penalised implicitly by the 3 s yellow. MAPPO trains on $\tilde{r}_i = r_i + 0.5\,\bar{r}_{\mathcal{N}(i)}$, adding half the neighbours' mean reward (cooperation).`],
  ["Timing", "A decision every 5 s, minimum green 10 s, yellow 3 s. Training episodes 30 min, evaluation episodes 60 min."],
];

export default function TeamPage() {
  return (
    <div className="mx-auto max-w-[1600px] px-4 py-8 sm:px-6 lg:py-10">
      <div className="mb-6 flex flex-col gap-2 md:mb-10">
        <h1 className="text-3xl font-semibold tracking-tight md:text-4xl">System architecture and team</h1>
        <p className="max-w-[65ch] text-muted">How the pieces fit together, the Markov decision process every agent solves, and who built which part.</p>
      </div>

      <section className="mb-10 md:mb-14">
        <h2 className="mb-5 text-xl font-semibold tracking-tight">Pipeline</h2>
        <Pipeline viewable={viewableFiles()} />
      </section>

      <section className="mb-10 grid gap-6 md:mb-14 lg:grid-cols-[1fr_1.4fr] lg:gap-8">
        <div>
          <h2 className="mb-3 text-xl font-semibold tracking-tight">The MDP of each agent</h2>
          <p className="max-w-[50ch] text-muted">
            Every intersection is an autonomous agent with only local sensing. Upstream decisions shape downstream arrivals, which is
            why coordination through shared neighbour information matters.
          </p>
          <div className="mt-6 flex items-center gap-3 rounded-2xl border border-border bg-surface p-4 sm:p-5">
            <Cpu size={28} weight="duotone" className="shrink-0 text-accent" />
            <p className="text-sm text-muted">
              Centralised training, decentralised execution: the MAPPO critic sees the whole network during training, but each light
              acts on its own observation at run time.
            </p>
          </div>
        </div>
        <dl className="grid gap-px overflow-hidden rounded-2xl border border-border bg-border">
          {MDP.map(([k, v]) => (
            <div key={k} className="grid gap-1 bg-surface p-4 sm:p-5 sm:grid-cols-[7rem_1fr] sm:gap-4">
              <dt className="font-semibold">{k}</dt>
              <dd className="text-sm leading-relaxed text-muted">
                <TexText>{v}</TexText>
              </dd>
            </div>
          ))}
        </dl>
      </section>

      <section>
        <div className="mb-5 flex flex-col gap-1">
          <h2 className="text-xl font-semibold tracking-tight">Team</h2>
          <p className="text-sm text-muted">Open a member to see what they built, the ideas behind it and the questions to expect.</p>
        </div>
        <StaggerGrid className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
          {TEAM.map((m, i) => {
            const Icon = MEMBER_ICON[m.icon];
            return (
              <MotionItem key={m.slug} className="h-full">
                <Link
                  href={`/team/${m.slug}`}
                  className="group relative flex h-full flex-col overflow-hidden rounded-2xl border border-border bg-surface p-5 transition-colors duration-300 hover:border-faint focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent sm:p-6"
                >
                  <span aria-hidden className="pointer-events-none absolute -right-16 -top-16 h-48 w-48 rounded-full bg-accent opacity-0 blur-3xl transition-opacity duration-500 group-hover:opacity-[0.12]" />
                  <div className="flex items-start justify-between gap-3">
                    <span className="grid h-11 w-11 place-items-center rounded-xl bg-accent-soft text-accent-text transition-transform duration-300 group-hover:scale-105">
                      <Icon size={22} weight="duotone" />
                    </span>
                    <span className="text-xs font-medium text-faint">Member {i + 1}</span>
                  </div>
                  <h3 className="mt-5 text-lg font-semibold leading-snug tracking-tight">{m.role}</h3>
                  <p className="mt-2 line-clamp-3 text-sm leading-relaxed text-muted">{m.summary}</p>
                  <div className="mb-5 mt-4 flex flex-wrap gap-1.5">
                    {m.tags.map((t) => (
                      <span key={t} className="rounded-full border border-border bg-surface-2 px-2.5 py-0.5 text-xs text-muted">
                        {t}
                      </span>
                    ))}
                  </div>
                  <div className="mt-auto flex items-center justify-between gap-3 border-t border-border pt-4">
                    <div className="min-w-0">
                      <p className="truncate font-semibold">
                        {m.name}
                      </p>
                      <p className="font-mono text-xs text-faint">{m.id}</p>
                    </div>
                    <span className="grid h-9 w-9 shrink-0 place-items-center rounded-full border border-border text-muted transition-all duration-300 group-hover:border-accent group-hover:bg-accent group-hover:text-zinc-950">
                      <ArrowUpRight size={16} weight="bold" className="transition-transform duration-300 group-hover:rotate-45" />
                    </span>
                  </div>
                </Link>
              </MotionItem>
            );
          })}
        </StaggerGrid>
      </section>
    </div>
  );
}
