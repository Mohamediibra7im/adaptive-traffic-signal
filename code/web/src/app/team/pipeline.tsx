"use client";

import Link from "next/link";
import { useEffect, useRef, useState } from "react";
import { AnimatePresence, motion, useReducedMotion } from "motion/react";
import { ArrowDown, Brain, ChartLineUp, Check, CheckCircle, Eye, FileCode, GitFork, Path } from "@phosphor-icons/react";
import { memberBySlug } from "@/lib/team";

const STEPS = [
  {
    icon: Path,
    title: "SUMO simulator",
    short: "Traffic world",
    body: "A microscopic traffic simulator moves every vehicle second by second through a 2x2 grid of signalised junctions.",
    facts: ["4 junctions, 2 lanes per approach (straight+right, left)", "Poisson demand: off-peak, peak, surge and incident", "Trip records give waiting time, travel time and throughput"],
    input: ["Road network", "Demand scenario and seed"],
    output: ["Lane queues and waiting times", "Per-vehicle trip records"],
    files: ["traffic_rl/env/scenarios.py", "traffic_rl/env/2x2.net.xml"],
    by: ["environment"],
  },
  {
    icon: GitFork,
    title: "Multi-agent env",
    short: "Agents and MDP",
    body: "Every traffic light becomes an agent that observes its own junction, picks the next green phase and receives a reward.",
    facts: ["14 local features, plus 4 neighbour queues with communication", "4 green phases, 3 s yellow, 10 s minimum green, decision every 5 s", "Reward: fewer queued cars and shorter waits; MAPPO adds half the neighbours' reward"],
    input: ["Lane state from SUMO"],
    output: ["Observation per agent", "Reward per agent"],
    files: ["traffic_rl/env/traffic_env.py", "traffic_rl/agents/baselines.py"],
    by: ["environment", "coordination"],
  },
  {
    icon: Brain,
    title: "Learning",
    short: "IDQN and MAPPO",
    body: "Two reinforcement-learning techniques learn a signal policy from experience on randomly mixed scenarios.",
    facts: ["IDQN: four Double DQN agents with replay buffers and soft target networks", "MAPPO: one shared actor and a centralised critic, clipped PPO with GAE", "MAPPO-noComm ablation isolates what communication adds"],
    input: ["Observations and rewards"],
    output: ["Trained IDQN policy", "Trained MAPPO policies"],
    files: ["traffic_rl/agents/dqn.py", "traffic_rl/agents/ppo.py"],
    by: ["idqn", "mappo"],
  },
  {
    icon: ChartLineUp,
    title: "Evaluation",
    short: "Fair comparison",
    body: "All five controllers are run under identical conditions on traffic none of the agents trained on.",
    facts: ["5 controllers, 4 scenarios, 3 held-out seeds, one-hour runs", "Waiting, travel time, time loss, throughput, queue and switches", "Convergence speed and milliseconds per decision"],
    input: ["Trained policies", "Fixed-time and Actuated baselines"],
    output: ["Result tables and charts", "Website data export"],
    files: ["traffic_rl/evaluation/evaluate.py", "traffic_rl/evaluation/plots.py"],
    by: ["evaluation"],
  },
  {
    icon: Eye,
    title: "Explainability",
    short: "Why it switched",
    body: "The trained policies are opened up so every phase change can be explained in terms of queues and waiting times.",
    facts: ["SHAP attributions for single decisions and on average", "Decision-tree surrogate turned into rules, with measured fidelity", "Counterfactuals: the smallest change that flips a decision"],
    input: ["Logged agent decisions"],
    output: ["Feature importance", "Rules and counterfactuals"],
    files: ["traffic_rl/xai/explain.py"],
    by: ["xai"],
  },
];

const EASE = [0.16, 1, 0.3, 1] as const;
const DWELL = 7; // seconds per stage while auto-playing

const initials = (name: string) => name.split(" ").slice(0, 2).map((w) => w[0]).join("");

/** The system pipeline as an interactive stepper. `viewable` lists the files the code viewer can open. */
export function Pipeline({ viewable }: { viewable: string[] }) {
  const reduce = useReducedMotion();
  const [active, setActive] = useState(0);
  const [auto, setAuto] = useState(!reduce);
  const [paused, setPaused] = useState(false);
  const s = STEPS[active];
  const track = useRef<HTMLDivElement>(null);

  // keep the active node visible when the timeline scrolls sideways (phones); horizontal only, never moves the page
  useEffect(() => {
    const el = track.current;
    const node = el?.querySelectorAll<HTMLElement>("[role=tab]")[active];
    if (el && node && el.scrollWidth > el.clientWidth)
      el.scrollTo({ left: node.offsetLeft - (el.clientWidth - node.offsetWidth) / 2, behavior: reduce ? "auto" : "smooth" });
  }, [active, reduce]);

  return (
    <div onMouseEnter={() => setPaused(true)} onMouseLeave={() => setPaused(false)} onFocus={() => setPaused(true)} onBlur={() => setPaused(false)}>
      {/* stage timeline: one track, a node per stage; the amber fill shows progress and the timer to the next stage */}
      <div ref={track}>
        <ol role="tablist" aria-label="Pipeline stages" className="relative grid grid-cols-5 pt-1">
          <span aria-hidden className="absolute left-[10%] right-[10%] top-[23px] h-[3px] sm:top-[30px] rounded-full bg-border">
            <motion.span
              className="absolute inset-y-0 left-0 rounded-full bg-accent"
              initial={false}
              animate={{ width: `${(active / (STEPS.length - 1)) * 100}%` }}
              transition={{ duration: reduce ? 0 : 0.6, ease: EASE }}
            />
            {auto && (
              <span
                key={active}
                className="absolute inset-y-0 origin-left rounded-full bg-accent/45"
                style={{
                  left: `${(active / (STEPS.length - 1)) * 100}%`,
                  width: active < STEPS.length - 1 ? `${100 / (STEPS.length - 1)}%` : 0,
                  animation: `pipeline-progress ${DWELL}s linear forwards`,
                  animationPlayState: paused ? "paused" : "running",
                }}
                onAnimationEnd={() => setActive((a) => (a + 1) % STEPS.length)}
              />
            )}
          </span>

          {STEPS.map((t, i) => {
            const on = i === active;
            const done = i < active;
            return (
              <li key={t.title} className="relative flex justify-center">
                <button
                  role="tab"
                  aria-selected={on}
                  aria-controls="pipeline-panel"
                  onClick={() => {
                    setActive(i);
                    setAuto(false);
                  }}
                  aria-label={t.title}
                  className="group flex w-full cursor-pointer flex-col items-center gap-3 rounded-2xl px-1 pb-1 text-center focus-visible:outline-2 focus-visible:outline-accent sm:px-2 sm:pb-2"
                >
                  <span className="relative grid h-10 w-10 place-items-center sm:h-[54px] sm:w-[54px]">
                    {on && !reduce && (
                      <motion.span
                        key={active}
                        aria-hidden
                        className="absolute inset-0 rounded-full border-2 border-accent"
                        initial={{ scale: 0.85, opacity: 0.7 }}
                        animate={{ scale: 1.45, opacity: 0 }}
                        transition={{ duration: 1.6, repeat: Infinity, ease: "easeOut" }}
                      />
                    )}
                    <span
                      className={`relative grid h-10 w-10 place-items-center rounded-full border-2 transition-all duration-300 sm:h-[54px] sm:w-[54px] ${
                        on
                          ? "scale-105 border-accent bg-accent text-zinc-950 shadow-[0_0_0_6px_color-mix(in_oklab,var(--accent)_18%,transparent)]"
                          : done
                            ? "border-accent/70 bg-accent-soft text-accent-text"
                            : "border-border bg-surface text-muted group-hover:border-faint group-hover:text-text"
                      }`}
                    >
                      <t.icon className="h-[18px] w-[18px] sm:h-[22px] sm:w-[22px]" weight={on ? "fill" : "duotone"} />
                      {done && (
                        <span className="absolute -bottom-1 -right-1 grid h-4 w-4 place-items-center rounded-full bg-accent text-zinc-950 ring-2 ring-bg sm:-bottom-0.5 sm:-right-0.5 sm:h-5 sm:w-5">
                          <Check size={9} weight="bold" />
                        </span>
                      )}
                    </span>
                  </span>
                  <span className="hidden min-w-0 sm:block">
                    <span className={`block text-sm font-semibold transition-colors ${on ? "text-text" : "text-muted group-hover:text-text"}`}>{t.title}</span>
                    <span className={`mt-0.5 block text-xs transition-colors ${on ? "text-accent-text" : "text-faint"}`}>{t.short}</span>
                  </span>
                </button>
              </li>
            );
          })}
        </ol>
      </div>

      {/* stage detail */}
      <div id="pipeline-panel" role="tabpanel" className="mt-3 overflow-hidden rounded-3xl border border-border bg-surface">
        <AnimatePresence mode="wait" initial={false}>
          <motion.div
            key={active}
            className="grid gap-6 p-5 sm:p-7 lg:grid-cols-[minmax(0,1.15fr)_minmax(0,1fr)] lg:gap-10 lg:p-8"
            initial={reduce ? false : { opacity: 0, x: 16, filter: "blur(6px)" }}
            animate={{ opacity: 1, x: 0, filter: "blur(0px)" }}
            exit={reduce ? undefined : { opacity: 0, x: -16, filter: "blur(6px)" }}
            transition={{ duration: 0.35, ease: EASE }}
          >
            <div className="flex flex-col gap-5">
              <div className="flex items-center gap-4">
                <span className="grid h-14 w-14 shrink-0 place-items-center rounded-2xl bg-accent-soft text-accent-text">
                  <s.icon size={30} weight="duotone" />
                </span>
                <div>
                  <p className="text-xs font-medium text-faint">
                    {active + 1} of {STEPS.length}
                  </p>
                  <h3 className="text-2xl font-semibold tracking-tight">{s.title}</h3>
                </div>
              </div>
              <p className="max-w-[60ch] leading-relaxed text-muted">{s.body}</p>
              <ul className="flex flex-col gap-2.5">
                {s.facts.map((f) => (
                  <li key={f} className="flex items-start gap-2.5 text-sm leading-relaxed">
                    <CheckCircle size={18} weight="fill" className="mt-0.5 shrink-0 text-accent" />
                    {f}
                  </li>
                ))}
              </ul>
            </div>

            <div className="flex flex-col gap-4">
              <div className="rounded-2xl border border-border bg-bg/50 p-4">
                <p className="mb-2 text-xs font-medium text-faint">Takes in</p>
                <div className="flex flex-wrap gap-1.5">
                  {s.input.map((x) => (
                    <span key={x} className="rounded-lg border border-border bg-surface px-2.5 py-1 text-xs font-medium">
                      {x}
                    </span>
                  ))}
                </div>
                <div className="my-2.5 flex items-center gap-2 text-accent">
                  <span className="h-px flex-1 bg-border" />
                  <ArrowDown size={14} weight="bold" />
                  <span className="h-px flex-1 bg-border" />
                </div>
                <p className="mb-2 text-xs font-medium text-faint">Produces</p>
                <div className="flex flex-wrap gap-1.5">
                  {s.output.map((x) => (
                    <span key={x} className="rounded-lg bg-accent-soft px-2.5 py-1 text-xs font-medium text-accent-text">
                      {x}
                    </span>
                  ))}
                </div>
              </div>

              <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-1 xl:grid-cols-2">
                <div>
                  <p className="mb-2 text-xs font-medium text-faint">Code</p>
                  <ul className="flex flex-col gap-1">
                    {s.files.map((f) => {
                      const label = (
                        <>
                          <FileCode size={14} className="shrink-0" />
                          <span className="truncate">{f.split("/").pop()}</span>
                        </>
                      );
                      return (
                        <li key={f}>
                          {viewable.includes(f) ? (
                            <Link href={`/code/${f}`} title={f} className="flex items-center gap-2 rounded-lg px-2 py-1.5 font-mono text-xs text-accent-text transition-colors hover:bg-surface-2">
                              {label}
                            </Link>
                          ) : (
                            <span className="flex items-center gap-2 px-2 py-1.5 font-mono text-xs text-muted">{label}</span>
                          )}
                        </li>
                      );
                    })}
                  </ul>
                </div>
                <div>
                  <p className="mb-2 text-xs font-medium text-faint">Built by</p>
                  <ul className="flex flex-col gap-1">
                    {s.by.map((slug) => {
                      const m = memberBySlug(slug)!;
                      return (
                        <li key={slug}>
                          <Link href={`/team/${slug}`} className="group flex items-center gap-2.5 rounded-lg px-2 py-1.5 transition-colors hover:bg-surface-2">
                            <span className="grid h-7 w-7 shrink-0 place-items-center rounded-full bg-surface-2 text-[11px] font-semibold text-muted ring-1 ring-border group-hover:text-accent-text">
                              {initials(m.name)}
                            </span>
                            <span className="truncate text-sm">{m.name}</span>
                          </Link>
                        </li>
                      );
                    })}
                  </ul>
                </div>
              </div>
            </div>
          </motion.div>
        </AnimatePresence>
      </div>
    </div>
  );
}
