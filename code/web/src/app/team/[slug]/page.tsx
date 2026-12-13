import type { Metadata } from "next";
import Link from "next/link";
import { Tex } from "@/components/tex";
import { Suspense } from "react";
import { notFound } from "next/navigation";
import { ArrowLeft, ArrowRight, ArrowUpRight, CheckCircle, FileCode, Plus } from "@phosphor-icons/react/dist/ssr";
import { TEAM, memberBySlug, memberIndex } from "@/lib/team";
import { isViewable } from "@/lib/source";
import { MEMBER_ICON } from "../icons";

export function generateStaticParams() {
  return TEAM.map((m) => ({ slug: m.slug }));
}

export async function generateMetadata({ params }: PageProps<"/team/[slug]">): Promise<Metadata> {
  const m = memberBySlug((await params).slug);
  if (!m) return {};
  return {
    title: m.role,
    description: m.summary,
    alternates: { canonical: `/team/${m.slug}` },
    openGraph: { title: `${m.role} | SignalMind`, description: m.summary, url: `/team/${m.slug}` },
    twitter: { card: "summary_large_image", title: `${m.role} | SignalMind`, description: m.summary },
  };
}

const SECTIONS = [
  ["built", "What was built"],
  ["ideas", "Key ideas"],
  ["code", "Where it lives in the code"],
  ["decisions", "Design decisions"],
  ["questions", "Discussion questions"],
] as const;

function SectionTitle({ id, children }: { id: string; children: React.ReactNode }) {
  return (
    <h2 id={id} className="mb-5 scroll-mt-24 text-xl font-semibold tracking-tight md:text-2xl">
      {children}
    </h2>
  );
}

// The member content reads URL params, so it sits in its own Suspense boundary; the page shell stays shared and instant.
export default function MemberPage({ params }: PageProps<"/team/[slug]">) {
  return (
    <Suspense fallback={<MemberSkeleton />}>
      <MemberContent params={params} />
    </Suspense>
  );
}

function MemberSkeleton() {
  return (
    <div className="mx-auto max-w-[1600px] px-4 py-8 sm:px-6 lg:py-10" aria-busy="true">
      <div className="mb-6 h-5 w-40 animate-pulse rounded-lg bg-surface-2" />
      <div className="h-80 animate-pulse rounded-3xl bg-surface-2" />
    </div>
  );
}

async function MemberContent({ params }: { params: Promise<{ slug: string }> }) {
  const { slug } = await params;
  const m = memberBySlug(slug);
  if (!m) notFound();
  const i = memberIndex(slug);
  const prev = TEAM[(i - 1 + TEAM.length) % TEAM.length];
  const next = TEAM[(i + 1) % TEAM.length];
  const Icon = MEMBER_ICON[m.icon];

  return (
    <div className="mx-auto max-w-[1600px] px-4 py-8 sm:px-6 lg:py-10">
      <Link href="/team" className="group mb-6 inline-flex items-center gap-2 text-sm text-muted transition-colors hover:text-text">
        <ArrowLeft size={16} weight="bold" className="transition-transform group-hover:-translate-x-0.5" />
        All team members
      </Link>

      {/* Header: who and what on the left, rubric coverage on the right */}
      <header className="relative mb-10 grid grid-cols-[minmax(0,1fr)] gap-6 overflow-hidden rounded-3xl border border-border bg-surface p-5 sm:p-8 md:mb-14 lg:grid-cols-[minmax(0,1fr)_360px] lg:gap-10 lg:p-10">
        <span aria-hidden className="pointer-events-none absolute -left-24 -top-32 h-80 w-80 rounded-full bg-accent opacity-[0.08] blur-3xl" />
        <div className="relative flex flex-col gap-5">
          <div className="flex items-center gap-3">
            <span className="grid h-12 w-12 place-items-center rounded-2xl bg-accent-soft text-accent-text">
              <Icon size={26} weight="duotone" />
            </span>
            <span className="text-sm font-medium text-muted">Member {i + 1} of {TEAM.length}</span>
          </div>
          <div>
            <h1 className="text-3xl font-semibold leading-tight tracking-tight md:text-4xl lg:text-5xl">{m.role}</h1>
            <div className="mt-3 flex flex-wrap items-center gap-x-3 gap-y-1">
              <p className="text-lg font-semibold">
                {m.name}
              </p>
              <span className="font-mono text-sm text-faint">{m.id}</span>
            </div>
          </div>
          <p className="max-w-[65ch] leading-relaxed text-muted">{m.summary}</p>
          <div className="flex flex-wrap items-center gap-2">
            {m.tags.map((t) => (
              <span key={t} className="rounded-full border border-border bg-surface-2 px-3 py-1 text-xs font-medium text-muted">
                {t}
              </span>
            ))}
          </div>
          {m.page && (
            <Link
              href={m.page.href}
              className="group inline-flex w-fit items-center gap-2 rounded-xl bg-accent px-4 py-2.5 text-sm font-semibold text-zinc-950 transition active:scale-[0.98] hover:brightness-110"
            >
              Open the {m.page.label}
              <ArrowUpRight size={16} weight="bold" className="transition-transform group-hover:rotate-45" />
            </Link>
          )}
        </div>

        <aside className="relative flex flex-col gap-5 rounded-2xl border border-border bg-bg/60 p-5">
          <div>
            <h2 className="text-sm font-semibold">Grading criteria covered</h2>
            <ul className="mt-3 flex flex-col gap-2.5">
              {m.rubric.map((r) => (
                <li key={r} className="flex items-start gap-2.5 text-sm">
                  <CheckCircle size={18} weight="fill" className="mt-px shrink-0 text-accent" />
                  {r}
                </li>
              ))}
            </ul>
          </div>
          <div className="border-t border-border pt-5">
            <h2 className="text-sm font-semibold">Works closely with</h2>
            <ul className="mt-3 flex flex-col gap-1">
              {m.worksWith.map((w) => {
                const o = memberBySlug(w.slug)!;
                const OIcon = MEMBER_ICON[o.icon];
                return (
                  <li key={w.slug}>
                    <Link href={`/team/${o.slug}`} className="group -mx-2 flex items-center gap-3 rounded-xl px-2 py-2 transition-colors hover:bg-surface-2">
                      <span className="grid h-8 w-8 shrink-0 place-items-center rounded-lg bg-surface-2 text-muted group-hover:text-accent-text">
                        <OIcon size={16} weight="duotone" />
                      </span>
                      <span className="min-w-0 flex-1">
                        <span className="block truncate text-sm font-medium">{o.role}</span>
                        <span className="block truncate text-xs text-faint">on {w.on}</span>
                      </span>
                      <ArrowRight size={14} className="shrink-0 text-faint transition-transform group-hover:translate-x-0.5" />
                    </Link>
                  </li>
                );
              })}
            </ul>
          </div>
        </aside>
      </header>

      <div className="grid grid-cols-[minmax(0,1fr)] gap-10 lg:grid-cols-[200px_minmax(0,1fr)] lg:gap-14">
        {/* On-page navigation (desktop) */}
        <nav aria-label="On this page" className="hidden lg:block">
          <ol className="sticky top-24 flex flex-col gap-1 border-l border-border">
            {SECTIONS.map(([id, label]) => (
              <li key={id}>
                <a href={`#${id}`} className="-ml-px block border-l border-transparent py-1.5 pl-4 text-sm text-muted transition-colors hover:border-accent hover:text-text">
                  {label}
                </a>
              </li>
            ))}
          </ol>
        </nav>

        <div className="flex min-w-0 flex-col gap-14 md:gap-16">
          <section>
            <SectionTitle id="built">What was built</SectionTitle>
            <ol className="grid gap-3 md:grid-cols-2">
              {m.built.map((b, k) => (
                <li key={b.title} className={`flex gap-4 rounded-2xl border border-border bg-surface p-5 ${k === 0 ? "md:col-span-2" : ""}`}>
                  <span className="grid h-8 w-8 shrink-0 place-items-center rounded-full border border-border font-mono text-xs font-semibold text-accent-text">{k + 1}</span>
                  <div>
                    <h3 className="font-semibold">{b.title}</h3>
                    <p className="mt-1 text-sm leading-relaxed text-muted">{b.body}</p>
                  </div>
                </li>
              ))}
            </ol>
          </section>

          <section>
            <SectionTitle id="ideas">Key ideas</SectionTitle>
            <div className="grid gap-3 md:grid-cols-2">
              {m.ideas.map((d) => (
                <div key={d.title} className="flex min-w-0 flex-col gap-3 rounded-2xl border border-border bg-surface p-5">
                  <h3 className="font-semibold">{d.title}</h3>
                  <p className="text-sm leading-relaxed text-muted">{d.body}</p>
                  {d.formula && (
                    <Tex block className="formula scroll-slim mt-auto overflow-x-auto rounded-xl border border-border bg-surface-2 px-4 py-3 text-text">
                      {d.formula}
                    </Tex>
                  )}
                </div>
              ))}
            </div>
          </section>

          <section>
            <SectionTitle id="code">Where it lives in the code</SectionTitle>
            <ul className="overflow-hidden rounded-2xl border border-border bg-surface">
              {m.files.map((f, k) => {
                const open = isViewable(f.path);
                const row = (
                  <>
                    <span className="flex min-w-0 items-start gap-2 font-mono text-[13px] text-accent-text">
                      <FileCode size={16} className="mt-0.5 shrink-0" />
                      <span className="break-all">{f.path}</span>
                    </span>
                    <span className="flex items-start justify-between gap-4 text-sm leading-relaxed text-muted">
                      {f.what}
                      {open ? (
                        <span className="hidden shrink-0 items-center gap-1 text-xs font-medium text-faint transition-colors group-hover:text-accent-text sm:inline-flex">
                          Open
                          <ArrowRight size={12} weight="bold" className="transition-transform group-hover:translate-x-0.5" />
                        </span>
                      ) : (
                        <span className="hidden shrink-0 text-xs text-faint sm:inline">{f.path.endsWith(".pt") ? "binary" : "generated later"}</span>
                      )}
                    </span>
                  </>
                );
                const cls = `grid gap-1.5 p-4 sm:grid-cols-[minmax(0,320px)_1fr] sm:gap-6 sm:p-5 ${k ? "border-t border-border" : ""}`;
                return (
                  <li key={f.path}>
                    {open ? (
                      <Link href={`/code/${f.path}`} className={`group ${cls} transition-colors hover:bg-surface-2`}>
                        {row}
                      </Link>
                    ) : (
                      <div className={cls}>{row}</div>
                    )}
                  </li>
                );
              })}
            </ul>
          </section>

          <section>
            <SectionTitle id="decisions">Design decisions</SectionTitle>
            <div className="grid gap-3 sm:grid-cols-2">
              {m.decisions.map((d) => (
                <div key={d.choice} className="rounded-2xl border border-border bg-surface p-5">
                  <p className="font-semibold leading-snug">{d.choice}</p>
                  <p className="mt-2 border-l-2 border-accent pl-3 text-sm leading-relaxed text-muted">{d.why}</p>
                </div>
              ))}
            </div>
          </section>

          <section>
            <SectionTitle id="questions">Discussion questions</SectionTitle>
            <div className="flex flex-col gap-2">
              {m.questions.map((q, k) => (
                <details key={q.q} className="group rounded-2xl border border-border bg-surface transition-colors open:border-faint" open={k === 0}>
                  <summary className="flex cursor-pointer list-none items-center justify-between gap-4 p-4 font-medium sm:p-5 [&::-webkit-details-marker]:hidden">
                    {q.q}
                    <Plus size={16} weight="bold" className="shrink-0 text-faint transition-transform duration-300 group-open:rotate-45 group-open:text-accent" />
                  </summary>
                  <p className="-mt-1 px-4 pb-4 text-sm leading-relaxed text-muted sm:px-5 sm:pb-5">{q.a}</p>
                </details>
              ))}
            </div>
          </section>

          {/* Previous / next member */}
          <nav aria-label="Other members" className="grid gap-3 border-t border-border pt-8 sm:grid-cols-2">
            {[
              { m: prev, dir: "Previous" as const },
              { m: next, dir: "Next" as const },
            ].map(({ m: o, dir }) => (
              <Link
                key={dir}
                href={`/team/${o.slug}`}
                className={`group flex flex-col gap-1 rounded-2xl border border-border bg-surface p-5 transition-colors hover:border-faint ${dir === "Next" ? "sm:items-end sm:text-right" : ""}`}
              >
                <span className="inline-flex items-center gap-1.5 text-xs text-faint">
                  {dir === "Previous" && <ArrowLeft size={12} weight="bold" className="transition-transform group-hover:-translate-x-0.5" />}
                  {dir}
                  {dir === "Next" && <ArrowRight size={12} weight="bold" className="transition-transform group-hover:translate-x-0.5" />}
                </span>
                <span className="font-semibold">{o.role}</span>
              </Link>
            ))}
          </nav>
        </div>
      </div>
    </div>
  );
}
