import type { Metadata } from "next";
import Link from "next/link";
import { notFound } from "next/navigation";
import { Suspense } from "react";
import { ArrowLeft, FileCode, ListBullets, Star } from "@phosphor-icons/react/dist/ssr";
import { CopyButton } from "@/components/copy-button";
import { TEAM } from "@/lib/team";
import { isViewable, loadSource, viewableFiles } from "@/lib/source";
import { MEMBER_ICON } from "../../team/icons";

type Params = Promise<{ path: string[] }>;

export function generateStaticParams() {
  return viewableFiles().map((p) => ({ path: p.split("/") }));
}

export async function generateMetadata({ params }: { params: Params }): Promise<Metadata> {
  const p = (await params).path.join("/");
  if (!isViewable(p)) return {};
  const what = TEAM.flatMap((m) => m.files).find((f) => f.path === p)?.what;
  return { title: p, description: what, alternates: { canonical: `/code/${p}` }, robots: { index: false, follow: true } };
}

const LANG_LABEL: Record<string, string> = { python: "Python", tsx: "TypeScript React", typescript: "TypeScript", xml: "SUMO XML", markdown: "Markdown", json: "JSON" };

// URL data is read inside Suspense so the page shell stays shared across files.
export default function CodePage({ params }: { params: Params }) {
  return (
    <Suspense
      fallback={
        <div className="mx-auto max-w-[1600px] px-4 py-8 sm:px-6 lg:py-10" aria-busy="true">
          <div className="mb-6 h-5 w-48 animate-pulse rounded-lg bg-surface-2" />
          <div className="h-[70vh] animate-pulse rounded-2xl bg-surface-2" />
        </div>
      }
    >
      <CodeContent params={params} />
    </Suspense>
  );
}

async function CodeContent({ params }: { params: Params }) {
  const p = (await params).path.map(decodeURIComponent).join("/");
  if (!isViewable(p)) notFound();
  const src = await loadSource(p);
  const owners = TEAM.flatMap((m) => m.files.filter((f) => f.path === p).map((f) => ({ m, what: f.what })));
  const first = owners[0].m;

  return (
    <div className="mx-auto max-w-[1600px] px-4 py-8 sm:px-6 lg:py-10">
      <Link href={`/team/${first.slug}`} className="group mb-6 inline-flex items-center gap-2 text-sm text-muted transition-colors hover:text-text">
        <ArrowLeft size={16} weight="bold" className="transition-transform group-hover:-translate-x-0.5" />
        Back to {first.role}
      </Link>

      <header className="mb-6 flex flex-col gap-5 md:mb-8">
        <div className="flex items-start gap-4">
          <span className="grid h-12 w-12 shrink-0 place-items-center rounded-2xl bg-accent-soft text-accent-text">
            <FileCode size={24} weight="duotone" />
          </span>
          <div className="min-w-0">
            <h1 className="truncate font-mono text-2xl font-semibold tracking-tight md:text-3xl">{src.name}</h1>
            <p className="mt-1 break-all font-mono text-sm text-faint">code/{src.path}</p>
          </div>
        </div>
        <div className="flex flex-wrap gap-2 text-xs">
          {[LANG_LABEL[src.lang] ?? src.lang, `${src.lines} lines`, `${(src.bytes / 1024).toFixed(1)} KB`].map((t) => (
            <span key={t} className="rounded-full border border-border bg-surface px-3 py-1 font-medium text-muted">
              {t}
            </span>
          ))}
          {src.highlights.length > 0 && (
            <span className="inline-flex items-center gap-1 rounded-full bg-accent-soft px-3 py-1 font-medium text-accent-text">
              <Star size={12} weight="fill" />
              {src.highlights.length} key parts highlighted
            </span>
          )}
        </div>
        <ul className="grid gap-2 md:grid-cols-2">
          {owners.map(({ m, what }) => {
            const Icon = MEMBER_ICON[m.icon];
            return (
              <li key={m.slug}>
                <Link href={`/team/${m.slug}`} className="group flex h-full items-start gap-3 rounded-2xl border border-border bg-surface p-4 transition-colors hover:border-faint">
                  <span className="grid h-8 w-8 shrink-0 place-items-center rounded-lg bg-surface-2 text-muted group-hover:text-accent-text">
                    <Icon size={16} weight="duotone" />
                  </span>
                  <span className="min-w-0">
                    <span className="block text-sm leading-relaxed">{what}</span>
                    <span className="mt-1 block text-xs text-faint">
                      {m.name}, {m.role}
                    </span>
                  </span>
                </Link>
              </li>
            );
          })}
        </ul>
      </header>

      <div className={`grid grid-cols-[minmax(0,1fr)] gap-5 lg:grid-cols-[minmax(0,1fr)_320px] lg:gap-6 ${src.outline.length > 0 ? "xl:grid-cols-[220px_minmax(0,1fr)_320px]" : ""}`}>
        {src.outline.length > 0 && (
          <aside className="hidden xl:block">
            <nav aria-label="Outline" className="sticky top-24 flex max-h-[calc(100dvh-7.5rem)] flex-col overflow-hidden rounded-2xl border border-border bg-surface">
              <h2 className="flex shrink-0 items-center gap-2 border-b border-border px-4 py-3 text-sm font-semibold">
                <ListBullets size={16} className="text-muted" />
                Outline
              </h2>
              <ul className="scroll-slim flex flex-col overflow-y-auto p-2">
                {src.outline.map((o) => (
                  <li key={o.line}>
                    <a
                      href={`#L${o.line}`}
                      className="flex items-baseline justify-between gap-2 rounded-lg px-2 py-1 font-mono text-xs text-muted transition-colors hover:bg-surface-2 hover:text-text"
                      style={{ paddingLeft: `${0.5 + o.depth * 0.875}rem` }}
                    >
                      <span className="truncate">{o.label}</span>
                      <span className="shrink-0 text-[10px] text-faint">{o.line}</span>
                    </a>
                  </li>
                ))}
              </ul>
            </nav>
          </aside>
        )}

        <section className="min-w-0 overflow-hidden rounded-2xl border border-border bg-surface lg:order-none">
          <div className="flex items-center justify-between gap-3 border-b border-border px-4 py-2.5">
            <span className="truncate font-mono text-xs text-muted">{src.path}</span>
            <CopyButton text={src.code} />
          </div>
          <div className="code-view scroll-slim overflow-x-auto" dangerouslySetInnerHTML={{ __html: src.html }} />
        </section>

        <aside className="order-first flex flex-col gap-5 lg:order-none">
          <div className="flex flex-col gap-5 lg:sticky lg:top-24">
            {src.highlights.length > 0 && (
              <nav aria-label="Key parts" className="flex flex-col overflow-hidden rounded-2xl border border-border bg-surface lg:max-h-[calc(100dvh-7.5rem)]">
                <h2 className="flex shrink-0 items-center gap-2 border-b border-border px-4 py-3 text-sm font-semibold">
                  <Star size={16} weight="fill" className="text-accent" />
                  What to focus on
                </h2>
                <ol className="scroll-slim flex flex-col gap-1 overflow-y-auto p-4 pt-2">
                  {src.highlights.map((h, k) => (
                    <li key={h.start}>
                      <a href={`#L${h.start}`} className="group -mx-2 flex gap-3 rounded-xl p-2 transition-colors hover:bg-surface-2">
                        <span className="mt-0.5 grid h-5 w-5 shrink-0 place-items-center rounded-full bg-accent text-[10px] font-semibold text-zinc-950">{k + 1}</span>
                        <span className="min-w-0">
                          <span className="flex items-baseline justify-between gap-2">
                            <span className="text-sm font-medium">{h.title}</span>
                            <span className="shrink-0 font-mono text-[11px] text-faint">
                              {h.start === h.end ? `L${h.start}` : `L${h.start}-${h.end}`}
                            </span>
                          </span>
                          <span className="mt-0.5 block text-xs leading-relaxed text-muted">{h.note}</span>
                        </span>
                      </a>
                    </li>
                  ))}
                </ol>
              </nav>
            )}

          </div>
        </aside>
      </div>
    </div>
  );
}
