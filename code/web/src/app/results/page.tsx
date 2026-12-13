"use client";

import { useMemo, useState } from "react";
import { Bar, BarChart, CartesianGrid, ErrorBar, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { useData } from "@/components/providers";
import { EmptyState, Panel, PanelHeader, Reveal, Segmented, Skeleton } from "@/components/ui";
import { METHOD_BLURB, METHOD_COLORS, SCENARIO_LABEL, cx, fmt } from "@/lib/format";
import type { EvalRow } from "@/lib/types";

const KPIS = {
  avg_waiting_time: { label: "Avg waiting time (s)", lower: true },
  avg_travel_time: { label: "Avg travel time (s)", lower: true },
  throughput: { label: "Throughput (vehicles)", lower: false },
  avg_queue: { label: "Avg halted vehicles", lower: true },
  switches_per_hour: { label: "Phase switches / hour", lower: true },
} as const;
type Kpi = keyof typeof KPIS;

const tooltipStyle = { background: "var(--surface)", border: "1px solid var(--border)", borderRadius: 10, fontSize: 12 };

function meanStd(rows: EvalRow[], k: Kpi) {
  const v = rows.map((r) => r[k] as number);
  const m = v.reduce((a, b) => a + b, 0) / v.length;
  const s = Math.sqrt(v.reduce((a, b) => a + (b - m) ** 2, 0) / Math.max(v.length - 1, 1));
  return { m, s };
}

export default function ResultsPage() {
  const { results, meta } = useData();
  const [kpi, setKpi] = useState<Kpi>("avg_waiting_time");
  const [curve, setCurve] = useState<"avg_waiting_time" | "cumulative_reward">("avg_waiting_time");
  const evalRows = results?.eval ?? [];
  const methods = (meta?.methods ?? []).filter((m) => evalRows.some((r) => r.method === m));
  const scenarios = meta?.scenarios ?? [];

  const overall = useMemo(() => {
    const fixed = evalRows.filter((r) => r.method === "Fixed-time");
    const fw = fixed.length ? meanStd(fixed, "avg_waiting_time").m : NaN;
    return methods.map((m) => {
      const rows = evalRows.filter((r) => r.method === m);
      const w = meanStd(rows, "avg_waiting_time").m;
      return {
        method: m,
        wait: w,
        imp: ((fw - w) / fw) * 100,
        travel: meanStd(rows, "avg_travel_time").m,
        thr: meanStd(rows, "throughput").m,
        sw: meanStd(rows, "switches_per_hour").m,
        ms: rows.reduce((a, r) => a + r.ms_per_decision, 0) / rows.length,
      };
    });
  }, [evalRows, methods]);
  const best = overall.reduce((b, r) => (!b || r.wait < b.wait ? r : b), null as (typeof overall)[number] | null);

  const barData = scenarios.map((s) => {
    const row: Record<string, number | string> = { scenario: SCENARIO_LABEL[s] ?? s };
    methods.forEach((m) => {
      const { m: mean, s: sd } = meanStd(evalRows.filter((r) => r.method === m && r.scenario === s), kpi);
      row[m] = Number(mean.toFixed(2));
      row[`${m}_sd`] = Number(sd.toFixed(2));
    });
    return row;
  });

  const curveData = useMemo(() => {
    const tr = results?.training ?? {};
    const n = Math.max(0, ...Object.values(tr).map((r) => r.length));
    const smooth = (arr: number[], i: number) => {
      const w = arr.slice(Math.max(0, i - 9), i + 1);
      return w.reduce((a, b) => a + b, 0) / w.length;
    };
    return Array.from({ length: n }, (_, i) => {
      const row: Record<string, number> = { episode: i };
      Object.entries(tr).forEach(([m, rows]) => {
        if (i < rows.length) row[m] = Number(smooth(rows.map((r) => r[curve]), i).toFixed(2));
      });
      return row;
    });
  }, [results, curve]);

  if (!results) {
    return (
      <div className="mx-auto max-w-[1600px] px-4 py-10 sm:px-6">
        <Skeleton className="mb-6 h-10 w-72" />
        <div className="grid gap-5 lg:grid-cols-2">
          <Skeleton className="h-80" />
          <Skeleton className="h-80" />
        </div>
      </div>
    );
  }

  return (
    <div className="mx-auto max-w-[1600px] px-4 py-8 sm:px-6 lg:py-10">
      <div className="mb-6 flex flex-col gap-2 md:mb-8">
        <h1 className="text-3xl font-semibold tracking-tight md:text-4xl">Experimental results</h1>
        <p className="max-w-[65ch] text-muted">
          Every controller was evaluated on four demand scenarios with three unseen random seeds each, using one-hour SUMO episodes.
          Numbers are means; error bars show one standard deviation.
        </p>
      </div>

      <div className="flex flex-col gap-5">
      {!evalRows.length ? (
        <EmptyState title="No evaluation results yet">Run <code className="font-mono">python main.py evaluate</code> and then <code className="font-mono">python main.py export-web</code>.</EmptyState>
      ) : (
        <>
          {/* overall table */}
          <Reveal>
            <Panel className="overflow-hidden">
              <PanelHeader title="Overall comparison" hint="Mean over all scenarios and seeds" />
              {/* phones: one card per controller instead of a sideways-scrolling table */}
              <ul className="flex flex-col gap-2 p-3 sm:hidden">
                {overall.map((r) => (
                  <li key={r.method} className={cx("rounded-xl border border-border p-3.5", best?.method === r.method ? "bg-accent-soft/50" : "bg-surface-2/40")}>
                    <div className="flex items-center justify-between gap-3">
                      <span className="flex items-center gap-2 font-medium">
                        <span className="h-2.5 w-2.5 rounded-full" style={{ background: METHOD_COLORS[r.method] }} />
                        {r.method}
                      </span>
                      <span className={cx("font-mono text-sm tabular-nums", r.imp > 0.5 ? "text-emerald-600 dark:text-emerald-400" : r.imp < -0.5 ? "text-rose-600 dark:text-rose-400" : "text-muted")}>
                        {r.method === "Fixed-time" ? "baseline" : `${r.imp > 0 ? "-" : "+"}${fmt(Math.abs(r.imp))}% wait`}
                      </span>
                    </div>
                    <p className="mt-1 text-xs text-muted">{METHOD_BLURB[r.method]}</p>
                    <dl className="mt-3 grid grid-cols-3 gap-x-3 gap-y-2.5 text-xs">
                      {[
                        ["Avg wait", `${fmt(r.wait)} s`],
                        ["Avg travel", `${fmt(r.travel)} s`],
                        ["Throughput", fmt(r.thr, 0)],
                        ["Switches/h", fmt(r.sw, 0)],
                        ["ms/decision", fmt(r.ms, 3)],
                      ].map(([k, v]) => (
                        <div key={k}>
                          <dt className="text-faint">{k}</dt>
                          <dd className="mt-0.5 font-mono text-sm tabular-nums text-text">{v}</dd>
                        </div>
                      ))}
                    </dl>
                  </li>
                ))}
              </ul>
              <div className="hidden overflow-x-auto p-2 sm:block sm:p-4">
                <table className="w-full min-w-[640px] text-sm">
                  <thead>
                    <tr className="text-left text-xs text-muted">
                      <th className="px-3 py-2 font-medium">Controller</th>
                      <th className="px-3 py-2 text-right font-medium">Avg wait (s)</th>
                      <th className="px-3 py-2 text-right font-medium">vs fixed-time</th>
                      <th className="px-3 py-2 text-right font-medium">Avg travel (s)</th>
                      <th className="px-3 py-2 text-right font-medium">Throughput</th>
                      <th className="px-3 py-2 text-right font-medium">Switches / h</th>
                      <th className="px-3 py-2 text-right font-medium">ms / decision</th>
                    </tr>
                  </thead>
                  <tbody>
                    {overall.map((r) => (
                      <tr key={r.method} className={cx("border-t border-border", best?.method === r.method && "bg-accent-soft/50")}>
                        <td className="px-3 py-3">
                          <div className="flex items-center gap-2 font-medium">
                            <span className="h-2.5 w-2.5 rounded-full" style={{ background: METHOD_COLORS[r.method] }} />
                            {r.method}
                          </div>
                          <div className="text-xs text-muted">{METHOD_BLURB[r.method]}</div>
                        </td>
                        <td className="px-3 py-3 text-right font-mono tabular-nums">{fmt(r.wait)}</td>
                        <td className={cx("px-3 py-3 text-right font-mono tabular-nums", r.imp > 0.5 ? "text-emerald-600 dark:text-emerald-400" : r.imp < -0.5 ? "text-rose-600 dark:text-rose-400" : "text-muted")}>
                          {r.method === "Fixed-time" ? "baseline" : `${r.imp > 0 ? "-" : "+"}${fmt(Math.abs(r.imp))}%`}
                        </td>
                        <td className="px-3 py-3 text-right font-mono tabular-nums">{fmt(r.travel)}</td>
                        <td className="px-3 py-3 text-right font-mono tabular-nums">{fmt(r.thr, 0)}</td>
                        <td className="px-3 py-3 text-right font-mono tabular-nums">{fmt(r.sw, 0)}</td>
                        <td className="px-3 py-3 text-right font-mono tabular-nums">{fmt(r.ms, 3)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </Panel>
          </Reveal>

          {/* per scenario bars */}
          <Reveal>
            <Panel>
              <PanelHeader
                title="Per-scenario comparison"
                hint={KPIS[kpi].lower ? "Lower is better" : "Higher is better"}
                right={<Segmented size="sm" value={kpi} onChange={setKpi} options={(Object.keys(KPIS) as Kpi[]).map((k) => ({ value: k, label: KPIS[k].label.split(" (")[0] }))} />}
              />
              <div className="h-[300px] p-2 sm:h-[380px] sm:p-5">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={barData} margin={{ top: 10, right: 10, left: -5, bottom: 0 }} barCategoryGap="22%">
                    <CartesianGrid stroke="var(--border)" strokeDasharray="3 3" vertical={false} />
                    <XAxis dataKey="scenario" stroke="var(--faint)" fontSize={12} tickLine={false} />
                    <YAxis width={40} stroke="var(--faint)" fontSize={11} tickLine={false} axisLine={false} />
                    <Tooltip contentStyle={tooltipStyle} cursor={{ fill: "var(--surface-2)" }} />
                    <Legend wrapperStyle={{ fontSize: 12 }} />
                    {methods.map((m) => (
                      <Bar key={m} dataKey={m} fill={METHOD_COLORS[m]} radius={[4, 4, 0, 0]}>
                        <ErrorBar dataKey={`${m}_sd`} stroke="var(--muted)" width={3} />
                      </Bar>
                    ))}
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </Panel>
          </Reveal>
        </>
      )}

      <div className="grid gap-5 lg:grid-cols-[minmax(0,1.6fr)_minmax(0,1fr)]">
        <Reveal>
          <Panel className="h-full">
            <PanelHeader
              title="Training curves"
              hint="10-episode moving average. Each episode is a random scenario (30 simulated minutes)."
              right={
                <Segmented
                  size="sm"
                  value={curve}
                  onChange={setCurve}
                  options={[
                    { value: "avg_waiting_time", label: "Waiting time" },
                    { value: "cumulative_reward", label: "Reward" },
                  ]}
                />
              }
            />
            {curveData.length ? (
              <div className="h-80 p-3 sm:p-5">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={curveData} margin={{ top: 5, right: 10, left: -5, bottom: 0 }}>
                    <CartesianGrid stroke="var(--border)" strokeDasharray="3 3" vertical={false} />
                    <XAxis dataKey="episode" stroke="var(--faint)" fontSize={11} tickLine={false} />
                    <YAxis width={40} stroke="var(--faint)" fontSize={11} tickLine={false} axisLine={false} />
                    <Tooltip contentStyle={tooltipStyle} />
                    <Legend wrapperStyle={{ fontSize: 12 }} />
                    {Object.keys(results.training ?? {}).map((m) => (
                      <Line key={m} dataKey={m} stroke={METHOD_COLORS[m]} strokeWidth={2} dot={false} isAnimationActive={false} />
                    ))}
                  </LineChart>
                </ResponsiveContainer>
              </div>
            ) : (
              <div className="p-4 sm:p-5">
                <EmptyState title="No training logs found">Train the agents with python main.py train, then export the web data.</EmptyState>
              </div>
            )}
          </Panel>
        </Reveal>

        <Reveal delay={0.05}>
          <Panel className="h-full">
            <PanelHeader title="Convergence analysis" hint="When the smoothed waiting time settles within 10% of its final level" />
            <div className="flex flex-col divide-y divide-border px-4 pb-3 sm:px-5 pt-2">
              {Object.entries(results.convergence ?? {}).map(([m, c]) => (
                <div key={m} className="grid grid-cols-2 gap-x-4 gap-y-1 py-4">
                  <div className="col-span-2 flex items-center gap-2 font-medium">
                    <span className="h-2.5 w-2.5 rounded-full" style={{ background: METHOD_COLORS[m] }} />
                    {m}
                  </div>
                  <span className="text-xs text-muted">Converged after</span>
                  <span className="text-right font-mono text-sm tabular-nums">{c.episodes_to_converge} episodes</span>
                  <span className="text-xs text-muted">Wait: first 10 to last 10</span>
                  <span className="text-right font-mono text-sm tabular-nums">
                    {fmt(c.first10_avg_wait)} to {fmt(c.final_avg_wait)} s
                  </span>
                  <span className="text-xs text-muted">Training time</span>
                  <span className="text-right font-mono text-sm tabular-nums">{fmt(c.training_time_min, 0)} min</span>
                </div>
              ))}
              {!Object.keys(results.convergence ?? {}).length && <p className="py-4 text-sm text-muted">Run python main.py plots to compute convergence.</p>}
            </div>
          </Panel>
        </Reveal>
      </div>
      </div>
    </div>
  );
}
