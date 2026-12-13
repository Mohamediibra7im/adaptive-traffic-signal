"use client";

import { ExplanationText } from "@/components/explanation-text";
import { ArrowCounterClockwise, Lightning, Pause, Play, Sparkle, SpeakerHigh, SpeakerSlash, WarningCircle } from "@phosphor-icons/react";
import { AnimatePresence, motion } from "motion/react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { CartesianGrid, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { NetworkCanvas } from "@/components/network-canvas";
import { useData } from "@/components/providers";
import { ShapBars } from "@/components/shap-bars";
import { Button, EmptyState, Field, Panel, PanelHeader, Segmented, Select, Skeleton, Stat } from "@/components/ui";
import { runSimulation } from "@/lib/api";
import { simSound } from "@/lib/sound";
import { METHOD_BLURB, METHOD_COLORS, PHASE_LABEL, SCENARIO_BLURB, SCENARIO_LABEL, cx, fmt, mmss } from "@/lib/format";
import type { Decision, Dir, SimResult } from "@/lib/types";

const SPEEDS = ["1", "5", "10", "25"] as const;
const DIRS: Dir[] = ["N", "S", "E", "W"];

export default function SimulatorPage() {
  const { meta, live } = useData();
  const [method, setMethod] = useState("MAPPO");
  const [compareWith, setCompareWith] = useState("none");
  const [scenario, setScenario] = useState("peak");
  const [seed, setSeed] = useState(3000);
  const [seconds, setSeconds] = useState(600);
  const [runs, setRuns] = useState<SimResult[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [selected, setSelected] = useState<string>("1");

  // playback state lives in refs so the canvas animates without React re-renders
  const timeRef = useRef(0);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState<(typeof SPEEDS)[number]>("10");
  const [t, setT] = useState(0);
  const duration = runs[0]?.frames.at(-1)?.t ?? 0;
  const [sound, setSound] = useState(false);
  const soundRef = useRef(false);
  const runsRef = useRef<SimResult[]>([]);
  useEffect(() => {
    runsRef.current = runs;
    soundRef.current = sound;
  }, [runs, sound]);
  useEffect(() => {
    if (sound && playing) simSound.start();
    else simSound.stop();
  }, [sound, playing]);
  useEffect(() => () => simSound.stop(), []);
  const toggleSound = () => {
    const on = !sound;
    if (on) simSound.start(); // inside the click, so the browser allows audio
    setSound(on);
  };

  const run = useCallback(async () => {
    setLoading(true);
    setError(null);
    setPlaying(false);
    try {
      const methods = compareWith === "none" ? [method] : [method, compareWith];
      const out = [];
      for (const m of methods) out.push(await runSimulation({ method: m, scenario, seed, seconds }, live));
      setRuns(out);
      timeRef.current = 0;
      setT(0);
      setPlaying(true);
    } catch (e) {
      setError(live ? String(e) : "This combination was not pre-computed. Start the Python backend to run any configuration live.");
    } finally {
      setLoading(false);
    }
  }, [method, compareWith, scenario, seed, seconds, live]);

  useEffect(() => {
    if (meta && !runs.length && !loading) run();
    // run once when metadata arrives
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [meta]);

  useEffect(() => {
    if (!playing) return;
    let raf = 0;
    let last = performance.now();
    let lastUi = 0;
    const tick = (now: number) => {
      const dt = (now - last) / 1000;
      last = now;
      timeRef.current = Math.min(timeRef.current + dt * Number(speed), duration);
      if (now - lastUi > 120) {
        setT(timeRef.current);
        lastUi = now;
        if (soundRef.current && runsRef.current[0]) simSound.update(frameAt(runsRef.current[0], timeRef.current), Number(speed));
      }
      if (timeRef.current >= duration) {
        setPlaying(false);
        setT(duration);
        return;
      }
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [playing, speed, duration]);

  const seek = (v: number) => {
    timeRef.current = v;
    setT(v);
  };

  const methodOptions = (meta?.methods ?? []).map((m) => ({ value: m, label: m, hint: METHOD_BLURB[m], color: METHOD_COLORS[m] }));
  const scenarioOptions = (meta?.scenarios ?? []).map((s) => ({ value: s, label: SCENARIO_LABEL[s] ?? s, hint: SCENARIO_BLURB[s] }));

  return (
    <div className="mx-auto max-w-[1600px] px-4 py-8 sm:px-6 lg:py-10">
      <div className="mb-6 flex flex-col gap-2 md:mb-8">
        <h1 className="text-3xl font-semibold tracking-tight md:text-4xl">Traffic simulator</h1>
        <p className="max-w-[65ch] text-muted">
          Four signalised intersections in SUMO, each run by its own agent. Pick a controller and a demand scenario, then click a
          junction to see why its agent acts the way it does.
        </p>
      </div>

      {/* controls */}
      <Panel className="mb-5 p-4 sm:p-5">
        <div className="grid grid-cols-2 gap-3 md:grid-cols-3 xl:grid-cols-[1fr_1fr_1fr_7rem_8rem_auto]">
          <Field label="Controller">
            <Select value={method} onChange={setMethod} options={methodOptions} />
          </Field>
          <Field label="Compare with">
            <Select value={compareWith} onChange={setCompareWith} options={[{ value: "none", label: "No comparison", hint: "Show a single controller" }, ...methodOptions.filter((o) => o.value !== method)]} />
          </Field>
          <Field label="Scenario">
            <Select value={scenario} onChange={setScenario} options={scenarioOptions} />
          </Field>
          <Field label="Seed">
            <input
              type="number"
              min={0}
              max={10000}
              value={seed}
              disabled={!live}
              onChange={(e) => setSeed(Number(e.target.value))}
              className="h-10 w-full rounded-[10px] border border-border bg-surface px-3 font-mono text-sm disabled:opacity-50"
            />
          </Field>
          <Field label="Duration">
            <Select
              value={String(seconds)}
              onChange={(v) => setSeconds(Number(v))}
              disabled={!live}
              options={[300, 600, 900, 1800].map((s) => ({ value: String(s), label: `${s / 60} min`, hint: `${s / 5} decisions per agent` }))}
            />
          </Field>
          <div className="col-span-2 flex items-end md:col-span-1">
            <Button onClick={run} disabled={loading || !meta} className="w-full xl:w-auto">
              <Lightning size={16} weight="fill" />
              {loading ? "Simulating" : live ? "Run in SUMO" : "Load run"}
            </Button>
          </div>
        </div>
        <p className="mt-3 text-xs text-muted">
          {SCENARIO_BLURB[scenario]} {!live && "Backend offline: seed and duration are fixed for pre-computed runs."}
        </p>
      </Panel>

      {error && (
        <div className="mb-5 flex items-start gap-3 rounded-2xl border border-rose-500/30 bg-rose-500/5 p-4 text-sm">
          <WarningCircle size={18} className="mt-0.5 shrink-0 text-rose-500" />
          <span>{error}</span>
        </div>
      )}

      {/* Phones: canvas, then the junction panel (so a tap on the map shows its explanation right below), then the chart.
          Desktop: canvas and chart on the left, panels in a sidebar. */}
      <div className="grid items-start gap-4 sm:gap-5 lg:grid-cols-[minmax(0,1fr)_380px]">
          <Panel className="p-2.5 sm:p-4 lg:col-start-1 lg:row-start-1">
            {!meta || (loading && !runs.length) ? (
              <Skeleton className="aspect-square w-full" />
            ) : runs.length ? (
              <div className={cx("grid gap-3", runs.length > 1 && "sm:grid-cols-2")}>
                {runs.map((r) => (
                  <div key={r.method} className="relative">
                    <NetworkCanvas
                      meta={meta}
                      frames={r.frames}
                      timeRef={timeRef}
                      selected={selected}
                      onSelect={setSelected}
                      label={r.method}
                    />
                    {loading && <div className="absolute inset-0 animate-pulse rounded-xl bg-bg/40" />}
                  </div>
                ))}
              </div>
            ) : (
              <EmptyState title="No simulation loaded">Choose a controller and scenario, then press run.</EmptyState>
            )}

            {/* playback */}
            <div className="mt-3 flex flex-wrap items-center gap-2 sm:mt-4 sm:gap-3">
              <Button variant="outline" icon aria-label={playing ? "Pause" : "Play"} onClick={() => (t >= duration ? (seek(0), setPlaying(true)) : setPlaying((p) => !p))} disabled={!runs.length}>
                {playing ? <Pause size={16} weight="fill" /> : <Play size={16} weight="fill" />}
              </Button>
              <Button variant="ghost" icon aria-label="Restart" onClick={() => seek(0)} disabled={!runs.length}>
                <ArrowCounterClockwise size={16} weight="bold" />
              </Button>
              <input
                type="range"
                min={0}
                max={duration || 1}
                step={1}
                value={t}
                onChange={(e) => seek(Number(e.target.value))}
                className="min-w-[140px] flex-1"
                aria-label="Simulation time"
              />
              <div className="flex w-full items-center justify-between gap-3 sm:w-auto">
                <span className="whitespace-nowrap font-mono text-sm tabular-nums text-muted">
                  {mmss(t)} / {mmss(duration)}
                </span>
                <div className="flex items-center gap-2">
                  <Segmented size="sm" value={speed} onChange={setSpeed} options={SPEEDS.map((s) => ({ value: s, label: `${s}x` }))} />
                  <Button
                    variant={sound ? "outline" : "ghost"}
                    icon
                    aria-label={sound ? "Turn sound off" : "Turn sound on"}
                    aria-pressed={sound}
                    title={sound ? "Sound on" : "Sound off"}
                    onClick={toggleSound}
                  >
                    {sound ? <SpeakerHigh size={16} weight="fill" /> : <SpeakerSlash size={16} weight="bold" />}
                  </Button>
                </div>
              </div>
            </div>
            <div className="mt-3 flex flex-wrap gap-x-4 gap-y-2 px-1 text-xs text-muted">
              <Legend color="var(--sig-green)" label="Green" />
              <Legend color="var(--sig-amber)" label="Yellow" />
              <Legend color="var(--sig-red)" label="Red / broken-down car" />
              <Legend color="var(--accent)" label="Stopped vehicle" />
            </div>
          </Panel>

          {runs.length > 0 && (
            <div className="order-last min-w-0 lg:order-none lg:col-start-1 lg:row-start-2">
              <QueueChart runs={runs} t={t} />
            </div>
          )}

        <aside className="flex min-w-0 flex-col gap-4 sm:gap-5 lg:col-start-2 lg:row-span-2 lg:row-start-1">
          {runs.length ? (
            <>
              <IntersectionPanel run={runs[0]} agent={selected} t={t} onSelect={setSelected} agents={meta?.agents ?? []} />
              <KpiPanel runs={runs} />
            </>
          ) : (
            <>
              <Skeleton className="h-80" />
              <Skeleton className="h-48" />
            </>
          )}
        </aside>
      </div>
    </div>
  );
}

function Legend({ color, label }: { color: string; label: string }) {
  return (
    <span className="inline-flex items-center gap-1.5">
      <span className="h-2.5 w-2.5 rounded-[3px]" style={{ background: color }} />
      {label}
    </span>
  );
}

function frameAt(run: SimResult, t: number) {
  const f = run.frames;
  let lo = 0, hi = f.length - 1;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (f[mid].t <= t) lo = mid;
    else hi = mid - 1;
  }
  return f[lo];
}

function IntersectionPanel({ run, agent, t, onSelect, agents }: { run: SimResult; agent: string; t: number; onSelect: (a: string) => void; agents: string[] }) {
  const frame = frameAt(run, t);
  const light = frame?.lights[agent];
  const mine = useMemo(() => run.decisions.filter((d) => d.agent === agent), [run, agent]);
  const current = useMemo(() => [...mine].reverse().find((d) => d.t <= t), [mine, t]);
  const lastExplained: Decision | undefined = useMemo(() => [...mine].reverse().find((d) => d.t <= t && d.explanation), [mine, t]);
  const switches = mine.filter((d) => d.t <= t && d.action !== d.phase_before).length;
  const isRl = !["Fixed-time", "Actuated"].includes(run.method);
  const maxQ = Math.max(1, ...DIRS.map((d) => light?.queue[d] ?? 0));

  return (
    <Panel>
      <PanelHeader
        title={`Intersection J${agent}`}
        hint={`${run.method} agent`}
        right={<Segmented size="sm" value={agent} onChange={onSelect} options={agents.map((a) => ({ value: a, label: `J${a}` }))} />}
      />
      <div className="flex flex-col gap-4 p-4 sm:gap-5 sm:p-5">
        <div className="flex items-center justify-between gap-3">
          <div>
            <p className="text-xs text-muted">Serving now</p>
            <p className="text-lg font-semibold">
              {light ? PHASE_LABEL[light.phase_name] : "-"}
              {light?.yellow && <span className="ml-2 rounded-full bg-amber-500/15 px-2 py-0.5 text-xs font-medium text-amber-600 dark:text-amber-400">yellow</span>}
            </p>
          </div>
          <div className="text-right">
            <p className="text-xs text-muted">Phase changes so far</p>
            <p className="font-mono text-lg font-semibold tabular-nums">{switches}</p>
          </div>
        </div>

        <div>
          <p className="mb-2 text-xs text-muted">Halted vehicles per approach</p>
          <div className="grid grid-cols-4 gap-2">
            {DIRS.map((d) => (
              <div key={d} className="flex flex-col items-center gap-1.5">
                <div className="relative h-16 w-full overflow-hidden rounded-[8px] bg-surface-2">
                  <motion.div
                    className="absolute inset-x-0 bottom-0 bg-accent/80"
                    animate={{ height: `${((light?.queue[d] ?? 0) / maxQ) * 100}%` }}
                    transition={{ type: "spring", stiffness: 160, damping: 22 }}
                  />
                </div>
                <span className="font-mono text-xs tabular-nums">
                  {d} {light?.queue[d] ?? 0}
                </span>
              </div>
            ))}
          </div>
        </div>

        {isRl && current?.scores && (
          <div>
            <p className="mb-2 text-xs text-muted">{run.method.startsWith("MAPPO") ? "Policy probability per phase" : "Q-value per phase"}</p>
            <div className="flex flex-col gap-1.5">
              {current.scores.map((s, i) => {
                const vals = current.scores!;
                const lo = Math.min(...vals), hi = Math.max(...vals);
                const w = run.method.startsWith("MAPPO") ? s * 100 : hi > lo ? ((s - lo) / (hi - lo)) * 100 : 100;
                return (
                  <div key={i} className="grid grid-cols-[6.5rem_1fr_3.5rem] items-center gap-2 text-xs">
                    <span className={cx(i === current.action ? "font-semibold text-text" : "text-muted")}>{PHASE_LABEL[["NS_through", "NS_left", "EW_through", "EW_left"][i]]}</span>
                    <div className="h-2 rounded-full bg-surface-2">
                      <div className="h-2 rounded-full transition-all" style={{ width: `${Math.max(w, 2)}%`, background: i === current.action ? "var(--accent)" : "var(--faint)" }} />
                    </div>
                    <span className="text-right font-mono tabular-nums text-muted">{s.toFixed(2)}</span>
                  </div>
                );
              })}
            </div>
          </div>
        )}

        <div className="border-t border-border pt-4">
          <div className="mb-2 flex items-center gap-2">
            <Sparkle size={15} weight="fill" className="text-accent" />
            <p className="text-sm font-semibold">Why the last phase change?</p>
          </div>
          <AnimatePresence mode="wait">
            {!isRl ? (
              <p key="rule" className="text-sm text-muted">
                {run.method === "Fixed-time"
                  ? "Fixed-time control follows a timer, not the traffic: about 32 s through and 12 s left-turn green for each axis."
                  : "Actuated control keeps green while vehicles still queue on the served lanes, up to a maximum green."}
              </p>
            ) : lastExplained?.explanation ? (
              <motion.div key={lastExplained.t} initial={{ opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }} className="flex flex-col gap-3">
                <p className="text-xs font-mono text-faint">at {mmss(lastExplained.t)}</p>
                <p className="text-sm leading-relaxed">
                  <ExplanationText>{lastExplained.explanation.text}</ExplanationText>
                </p>
                <ShapBars shap={lastExplained.explanation.shap} top={6} />
                {lastExplained.explanation.counterfactual && (
                  <p className="rounded-[10px] bg-accent-soft p-3 text-xs leading-relaxed text-accent-text">
                    <span className="font-semibold">What-if: </span>
                    <ExplanationText>{lastExplained.explanation.counterfactual.text}</ExplanationText>
                  </p>
                )}
              </motion.div>
            ) : (
              <p key="none" className="text-sm text-muted">No phase change at this intersection yet. Let the simulation run.</p>
            )}
          </AnimatePresence>
        </div>
      </div>
    </Panel>
  );
}

function KpiPanel({ runs }: { runs: SimResult[] }) {
  const [a, b] = runs;
  const delta = (x: number, y: number, lowerBetter = true) => {
    const p = ((x - y) / y) * 100;
    return { text: `${p > 0 ? "+" : ""}${p.toFixed(1)}% vs ${b.method}`, good: lowerBetter ? p < 0 : p > 0 };
  };
  return (
    <Panel>
      <PanelHeader title="Episode results" hint={`${a.method}${b ? ` vs ${b.method}` : ""}, from SUMO trip data`} />
      <div className="grid grid-cols-2 gap-4 p-4 sm:gap-5 sm:p-5">
        {[
          ["Avg waiting", a.metrics.avg_waiting_time, b?.metrics.avg_waiting_time, "s", true],
          ["Avg travel time", a.metrics.avg_travel_time, b?.metrics.avg_travel_time, "s", true],
          ["Throughput", a.metrics.throughput, b?.metrics.throughput, "veh", false],
          ["Avg halted", a.metrics.avg_queue, b?.metrics.avg_queue, "veh", true],
        ].map(([label, v, w, unit, lower]) => {
          const d = b ? delta(v as number, w as number, lower as boolean) : null;
          return <Stat key={`${label}-${a.method}-${a.scenario}`} label={label as string} value={fmt(v as number)} num={v as number} decimals={label === "Throughput" ? 0 : 1} unit={unit as string} delta={d?.text} good={d?.good} />;
        })}
      </div>
      <p className="px-4 pb-4 text-xs sm:px-5 sm:pb-5 text-muted">{METHOD_BLURB[a.method]}</p>
    </Panel>
  );
}

function QueueChart({ runs, t }: { runs: SimResult[]; t: number }) {
  const data = runs[0].series.map((p, i) => {
    const row: Record<string, number> = { t: p.t };
    runs.forEach((r) => (row[r.method] = r.series[i]?.stopped ?? NaN));
    return row;
  });
  return (
    <Panel>
      <PanelHeader title="Halted vehicles in the network" hint="Lower is better. The marker follows the playback." />
      <div className="h-64 p-3 sm:p-5">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={data} margin={{ top: 5, right: 10, left: -10, bottom: 0 }}>
            <CartesianGrid stroke="var(--border)" strokeDasharray="3 3" vertical={false} />
            <XAxis dataKey="t" tickFormatter={mmss} stroke="var(--faint)" fontSize={11} tickLine={false} />
            <YAxis stroke="var(--faint)" fontSize={11} tickLine={false} axisLine={false} />
            <Tooltip
              contentStyle={{ background: "var(--surface)", border: "1px solid var(--border)", borderRadius: 10, fontSize: 12 }}
              labelFormatter={(v) => mmss(Number(v))}
            />
            {runs.map((r) => (
              <Line key={r.method} type="monotone" dataKey={r.method} stroke={METHOD_COLORS[r.method]} strokeWidth={2} dot={false} isAnimationActive={false} />
            ))}
            <ReferenceLine x={Math.round(t / 5) * 5} stroke="var(--accent)" strokeDasharray="4 3" />
          </LineChart>
        </ResponsiveContainer>
      </div>
    </Panel>
  );
}
