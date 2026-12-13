"use client";

import { ArrowRight, Brain, ChartBar, Eye, Users } from "@phosphor-icons/react";
import { motion, useReducedMotion } from "motion/react";
import Link from "next/link";
import { useEffect, useMemo, useRef, useState } from "react";
import { NetworkCanvas } from "@/components/network-canvas";
import { useData } from "@/components/providers";
import { CountUp, Reveal, Skeleton, Stagger, staggerItem } from "@/components/ui";
import { METHOD_COLORS, SCENARIO_LABEL, fmt } from "@/lib/format";
import type { SimResult } from "@/lib/types";

function HeroReplay() {
  const { meta } = useData();
  const [sim, setSim] = useState<SimResult | null>(null);
  const timeRef = useRef(0);
  useEffect(() => {
    fetch("/data/sims/MAPPO_peak.json")
      .then((r) => (r.ok ? r.json() : null))
      .then(setSim)
      .catch(() => setSim(null));
  }, []);
  useEffect(() => {
    if (!sim) return;
    const end = sim.frames.at(-1)?.t ?? 0;
    let raf = 0;
    let last = performance.now();
    const tick = (now: number) => {
      timeRef.current = (timeRef.current + ((now - last) / 1000) * 6) % end;
      last = now;
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [sim]);
  if (!meta || !sim) return <Skeleton className="aspect-square w-full" />;
  return <NetworkCanvas meta={meta} frames={sim.frames} timeRef={timeRef} label="MAPPO, morning peak, replay" />;
}

export default function Home() {
  const { results } = useData();
  const reduce = useReducedMotion();

  const headline = useMemo(() => {
    const rows = results?.eval ?? [];
    if (!rows.length) return null;
    const mean = (m: string, k: "avg_waiting_time" | "avg_travel_time" | "throughput") => {
      const r = rows.filter((x) => x.method === m);
      return r.reduce((a, x) => a + x[k], 0) / r.length;
    };
    const methods = [...new Set(rows.map((r) => r.method))];
    const rl = methods.filter((m) => !["Fixed-time", "Actuated"].includes(m));
    const best = rl.reduce((b, m) => (mean(m, "avg_waiting_time") < mean(b, "avg_waiting_time") ? m : b), rl[0]);
    const fw = mean("Fixed-time", "avg_waiting_time");
    const aw = mean("Actuated", "avg_waiting_time");
    const bw = mean(best, "avg_waiting_time");
    const perScenario = [...new Set(rows.map((r) => r.scenario))].map((s) => {
      const w = (m: string) => {
        const r = rows.filter((x) => x.method === m && x.scenario === s);
        return r.reduce((a, x) => a + x.avg_waiting_time, 0) / r.length;
      };
      return { s, imp: ((w("Fixed-time") - w(best)) / w("Fixed-time")) * 100 };
    });
    return { best, fw, aw, bw, imp: ((fw - bw) / fw) * 100, impA: ((aw - bw) / aw) * 100, perScenario };
  }, [results]);

  return (
    <div>
      {/* hero */}
      <section className="mx-auto grid max-w-[1600px] items-center gap-8 px-4 pb-12 pt-8 sm:px-6 md:pb-16 md:pt-16 lg:grid-cols-[1.05fr_1fr] lg:gap-16">
        <motion.div
          initial={reduce ? false : { opacity: 0, y: 18 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.7, ease: [0.16, 1, 0.3, 1] }}
          className="flex flex-col gap-6"
        >
          <h1 className="text-4xl font-semibold leading-[1.05] tracking-tighter md:text-5xl lg:text-6xl" aria-label="Traffic lights that learn from the queue.">
            {"Traffic lights that learn from the queue.".split(" ").map((w, i) => (
              <motion.span
                key={i}
                aria-hidden
                className="inline-block pr-[0.25em]"
                initial={reduce ? false : { opacity: 0, y: "0.4em", filter: "blur(6px)" }}
                animate={{ opacity: 1, y: 0, filter: "blur(0px)" }}
                transition={{ delay: 0.05 + i * 0.06, duration: 0.6, ease: [0.16, 1, 0.3, 1] }}
              >
                {w}
              </motion.span>
            ))}
          </h1>
          <p className="max-w-[48ch] text-lg leading-relaxed text-muted">
            Four cooperating reinforcement-learning agents control a SUMO road network, and explain every phase change they make.
          </p>
          <div className="flex flex-wrap gap-3">
            <Link
              href="/simulator"
              className="inline-flex h-11 items-center gap-2 rounded-[10px] bg-text px-5 text-sm font-medium text-bg transition hover:opacity-90 active:scale-[0.98]"
            >
              Open the simulator <ArrowRight size={16} weight="bold" />
            </Link>
            <Link
              href="/results"
              className="inline-flex h-11 items-center gap-2 rounded-[10px] border border-border bg-surface px-5 text-sm font-medium transition hover:bg-surface-2 active:scale-[0.98]"
            >
              See the results
            </Link>
          </div>
        </motion.div>
        <motion.div
          initial={reduce ? false : { opacity: 0, scale: 0.97 }}
          animate={{ opacity: 1, scale: 1 }}
          transition={{ duration: 0.8, delay: 0.1, ease: [0.16, 1, 0.3, 1] }}
          className="rounded-3xl border border-border bg-surface p-3 shadow-[0_24px_80px_-32px_rgba(24,24,27,0.35)]"
        >
          <HeroReplay />
        </motion.div>
      </section>

      {/* key numbers */}
      {(results === null || headline) && (
      <section className="border-y border-border bg-surface">
        <div className="mx-auto grid max-w-[1600px] grid-cols-2 gap-6 px-4 py-8 sm:px-6 md:grid-cols-4 md:gap-8 md:py-10">
          {headline ? (
            <>
              <Num label={`Waiting-time change vs fixed-time (${headline.best})`} value={-headline.imp} suffix="%" decimals={0} signed />
              <Num label="Waiting-time change vs actuated" value={-headline.impA} suffix="%" decimals={0} signed />
              <Num label="Average wait, fixed-time" value={headline.fw} suffix=" s" />
              <Num label={`Average wait, ${headline.best}`} value={headline.bw} suffix=" s" />
            </>
          ) : (
            Array.from({ length: 4 }, (_, i) => <Skeleton key={i} className="h-16" />)
          )}
        </div>
      </section>
      )}

      {/* problem */}
      <section className={`mx-auto grid max-w-[1600px] gap-8 px-4 py-12 sm:px-6 md:py-20 ${headline ? "lg:grid-cols-2 lg:gap-16" : ""}`}>
        <div>
          <h2 className="text-2xl font-semibold tracking-tight md:text-3xl">Fixed timing plans cannot see the road.</h2>
          <p className="mt-4 max-w-[60ch] leading-relaxed text-muted">
            Most junctions still run a timer tuned for an average day. Rush hours, surges and incidents break that plan. And because one
            light shapes the arrivals at the next, junctions cannot be optimised in isolation. Learned controllers fix both problems, but
            only if engineers can trust them, which is why every decision here comes with an explanation.
          </p>
        </div>
        {headline && (
        <Reveal delay={0.08}>
          {(
            <div className="flex flex-col gap-4">
              <p className="text-sm text-muted">Waiting-time reduction of {headline.best} vs fixed-time, by scenario</p>
              {headline.perScenario.map((p) => (
                <div key={p.s} className="grid grid-cols-[7.5rem_1fr_4rem] items-center gap-3 text-sm">
                  <span className="text-muted">{SCENARIO_LABEL[p.s] ?? p.s}</span>
                  <motion.div
                    initial={{ scaleX: 0 }}
                    whileInView={{ scaleX: 1 }}
                    viewport={{ once: true }}
                    transition={{ duration: 0.8, ease: [0.16, 1, 0.3, 1] }}
                    className="h-3 origin-left rounded-full"
                    style={{ width: `${Math.min(Math.max(p.imp, 2), 100)}%`, background: METHOD_COLORS[headline.best] }}
                  />
                  <span className="text-right font-mono tabular-nums">{fmt(p.imp, 0)}%</span>
                </div>
              ))}
            </div>
          )}
        </Reveal>
        )}
      </section>

      {/* explore */}
      <section className="mx-auto max-w-[1600px] px-4 pb-14 sm:px-6 md:pb-24">
        <Stagger className="grid gap-4 md:grid-cols-6">
          <ExploreCard
            href="/simulator"
            className="md:col-span-4 md:row-span-2"
            icon={<Brain size={28} weight="duotone" />}
            title="Watch the agents work"
            body="Run any controller live in SUMO, compare two side by side, and click a junction to read the reason behind its last phase change."
            tint
          />
          <ExploreCard href="/results" className="md:col-span-2" icon={<ChartBar size={28} weight="duotone" />} title="Results" body="Five controllers, four scenarios, learning curves." />
          <ExploreCard href="/explain" className="md:col-span-2" icon={<Eye size={28} weight="duotone" />} title="Explainability" body="SHAP, decision rules and a what-if lab." />
          <ExploreCard href="/team" className="md:col-span-6" icon={<Users size={28} weight="duotone" />} title="System and team" body="Architecture, the MDP behind every agent, and who built which part." />
        </Stagger>
      </section>
    </div>
  );
}

function Num({ label, value, suffix, decimals = 1, signed }: { label: string; value: number; suffix?: string; decimals?: number; signed?: boolean }) {
  return (
    <div className="flex flex-col gap-1">
      <span className="font-mono text-3xl font-semibold tracking-tight tabular-nums md:text-4xl">
        <CountUp value={value} decimals={decimals} suffix={suffix} prefix={signed && value > 0 ? "+" : ""} />
      </span>
      <span className="text-sm text-muted">{label}</span>
    </div>
  );
}

function ExploreCard({ href, icon, title, body, className, tint }: { href: string; icon: React.ReactNode; title: string; body: string; className?: string; tint?: boolean }) {
  return (
    <motion.div variants={staggerItem} whileHover={{ y: -3 }} whileTap={{ scale: 0.985 }} className={className}>
    <Link
      href={href}
      className={`group flex h-full flex-col justify-between gap-4 rounded-2xl border border-border p-5 transition-colors hover:border-faint md:gap-6 md:p-6 ${tint ? "bg-accent-soft" : "bg-surface"}`}
    >
      <span className={tint ? "text-accent-text" : "text-accent"}>{icon}</span>
      <div>
        <h3 className={`flex items-center gap-2 text-lg font-semibold ${tint ? "text-accent-text" : ""}`}>
          {title}
          <ArrowRight size={16} weight="bold" className="transition-transform group-hover:translate-x-1" />
        </h3>
        <p className={`mt-1 max-w-[52ch] text-sm leading-relaxed ${tint ? "text-accent-text/80" : "text-muted"}`}>{body}</p>
      </div>
    </Link>
    </motion.div>
  );
}
