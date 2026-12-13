"use client";

import { ExplanationText } from "@/components/explanation-text";
import { Cpu, Flask, Sparkle, TreeStructure } from "@phosphor-icons/react";
import { useEffect, useMemo, useRef, useState } from "react";
import { Bar, BarChart, CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { useData } from "@/components/providers";
import { ShapBars } from "@/components/shap-bars";
import { Button, Chip, EmptyState, Panel, PanelHeader, Reveal, Segmented, Skeleton } from "@/components/ui";
import { explain } from "@/lib/api";
import { FEATURE_LABEL, METHOD_COLORS, PHASE_LABEL, cx, fmt, mmss } from "@/lib/format";
import type { Explanation } from "@/lib/types";

type XMethod = "MAPPO" | "IDQN";
const tooltipStyle = { background: "var(--surface)", border: "1px solid var(--border)", borderRadius: 10, fontSize: 12 };

export default function ExplainPage() {
  const { results, meta, live } = useData();
  const [method, setMethod] = useState<XMethod>("MAPPO");
  const rep = results?.xai?.[method];
  const shapGlobal = results?.shap_global?.[method];

  if (!results || !meta) {
    return (
      <div className="mx-auto max-w-[1600px] px-4 py-10 sm:px-6">
        <Skeleton className="mb-6 h-10 w-72" />
        <Skeleton className="h-96" />
      </div>
    );
  }

  const globalData = Object.entries(shapGlobal ?? {})
    .filter(([, v]) => v > 1e-6)
    .sort((a, b) => b[1] - a[1])
    .slice(0, 10)
    .map(([k, v]) => ({ feature: FEATURE_LABEL(k), value: Number(v.toFixed(4)) }));
  const depthData = Object.entries(rep?.fidelity_by_depth ?? {}).map(([d, v]) => ({ depth: Number(d), fidelity: Number((v * 100).toFixed(1)) }));

  return (
    <div className="mx-auto max-w-[1600px] px-4 py-8 sm:px-6 lg:py-10">
      <div className="mb-6 flex flex-col gap-4 md:mb-8 md:flex-row md:items-end md:justify-between">
        <div className="flex flex-col gap-2">
          <h1 className="text-3xl font-semibold tracking-tight md:text-4xl">Explainable decisions</h1>
          <p className="max-w-[65ch] text-muted">
            Three XAI methods open up the neural policies: SHAP attributions, a decision-tree surrogate with measured fidelity, and
            counterfactual what-if analysis on real logged decisions.
          </p>
        </div>
        <Segmented value={method} onChange={setMethod} options={[{ value: "MAPPO", label: "MAPPO" }, { value: "IDQN", label: "IDQN" }]} />
      </div>

      {!rep ? (
        <EmptyState title="No XAI results yet">Run <code className="font-mono">python main.py explain</code> and export the web data.</EmptyState>
      ) : (
        <div className="flex flex-col gap-5">
          <div className="grid grid-cols-2 gap-px overflow-hidden rounded-2xl border border-border bg-border md:grid-cols-4">
            {[
              ["Surrogate fidelity (depth 4)", `${fmt(rep.surrogate_fidelity * 100)}%`],
              ["Agrees with actuated", `${fmt(rep.agreement_with_actuated * 100)}%`],
              ["Most influential input", FEATURE_LABEL(Object.keys(rep.top_features)[0] ?? "-")],
              ["Quick flips (peak, all junctions)", String(Object.values(rep.flip_analysis).reduce((a, f) => a + f.quick_flips, 0))],
            ].map(([k, v]) => (
              <div key={k} className="bg-surface p-4 sm:p-5">
                <p className="text-xs text-muted">{k}</p>
                <p className="mt-1 truncate font-mono text-xl font-semibold tabular-nums">{v}</p>
              </div>
            ))}
          </div>

          <div className="grid gap-5 lg:grid-cols-2">
            <Reveal>
              <Panel className="h-full">
                <PanelHeader title="Global feature importance (SHAP)" hint="Mean |SHAP value| over 120 logged decisions" />
                <div className="h-80 p-3 sm:p-5">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={globalData} layout="vertical" margin={{ left: 0, right: 10 }}>
                      <CartesianGrid stroke="var(--border)" strokeDasharray="3 3" horizontal={false} />
                      <XAxis type="number" stroke="var(--faint)" fontSize={11} tickLine={false} />
                      <YAxis type="category" dataKey="feature" stroke="var(--faint)" fontSize={11} width={110} tickLine={false} axisLine={false} />
                      <Tooltip contentStyle={tooltipStyle} cursor={{ fill: "var(--surface-2)" }} />
                      <Bar dataKey="value" fill={METHOD_COLORS[method]} radius={[0, 4, 4, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </Panel>
            </Reveal>
            <Reveal delay={0.05}>
              <Panel className="h-full">
                <PanelHeader title="Surrogate fidelity vs tree depth" hint="Accuracy of the tree at imitating the policy on held-out decisions" />
                <div className="h-80 p-3 sm:p-5">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={depthData} margin={{ top: 10, right: 15, left: -10 }}>
                      <CartesianGrid stroke="var(--border)" strokeDasharray="3 3" vertical={false} />
                      <XAxis dataKey="depth" stroke="var(--faint)" fontSize={11} tickLine={false} />
                      <YAxis domain={[0, 100]} unit="%" stroke="var(--faint)" fontSize={11} tickLine={false} axisLine={false} />
                      <Tooltip contentStyle={tooltipStyle} />
                      <Line dataKey="fidelity" stroke="var(--accent)" strokeWidth={2.5} dot={{ r: 3 }} />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </Panel>
            </Reveal>
          </div>

          <Reveal>
            <Panel>
              <PanelHeader title="Explained decisions from a real run" hint="Peak scenario, unseen seed. Each card is one decision the agent actually took." />
              <div className="grid gap-4 p-4 sm:p-5 md:grid-cols-2 xl:grid-cols-3">
                {rep.examples.map((e, i) => (
                  <div key={i} className="flex flex-col gap-3 rounded-xl border border-border p-4">
                    <div className="flex flex-wrap items-center gap-2">
                      <Chip>J{e.agent}</Chip>
                      <Chip>{mmss(e.t)}</Chip>
                      <Chip color={e.keep ? "var(--faint)" : "var(--accent)"}>{e.keep ? "keep" : "switch"} {PHASE_LABEL[e.action_name]}</Chip>
                    </div>
                    <p className="text-sm leading-relaxed">
                      <ExplanationText>{e.text}</ExplanationText>
                    </p>
                    <ShapBars shap={e.shap} top={5} />
                    <p className="mt-auto text-xs text-muted">
                      Actuated controller would choose: <span className="font-medium text-text">{PHASE_LABEL[e.actuated_action]}</span>
                    </p>
                    {e.counterfactual && <p className="rounded-[10px] bg-accent-soft p-3 text-xs leading-relaxed text-accent-text">
                      <ExplanationText>{e.counterfactual.text}</ExplanationText>
                    </p>}
                  </div>
                ))}
              </div>
            </Panel>
          </Reveal>

          <div className="grid gap-5 lg:grid-cols-[minmax(0,1fr)_minmax(0,1.1fr)]">
            <Reveal>
              <Panel className="h-full">
                <PanelHeader title="Readable rules" hint="Decision-tree surrogate exported as IF-THEN rules" right={<TreeStructure size={20} className="text-muted" />} />
                <pre className="m-3 max-h-[420px] sm:m-5 sm:max-h-[520px] overflow-auto rounded-xl bg-surface-2 p-4 font-mono text-[11.5px] leading-relaxed text-muted">{results.rules?.[method] ?? "No rules exported."}</pre>
              </Panel>
            </Reveal>
            <Reveal delay={0.05}>
              <WhatIfLab method={method} live={live} featureNames={meta.feature_names} seed={rep.examples[0]} agents={meta.agents} />
            </Reveal>
          </div>
        </div>
      )}
    </div>
  );
}

function WhatIfLab({
  method,
  live,
  featureNames,
  seed,
  agents,
}: {
  method: XMethod;
  live: boolean;
  featureNames: string[];
  seed?: Explanation & { t: number };
  agents: string[];
}) {
  const [agent, setAgent] = useState(seed?.agent ?? "1");
  const [phase, setPhase] = useState(0);
  const [x, setX] = useState<Record<string, number>>(() => Object.fromEntries(featureNames.map((f) => [f, 0.2])));
  const [scores, setScores] = useState<number[] | null>(null);
  const [full, setFull] = useState<Explanation | null>(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);

  const sliders = featureNames.filter((f) => f.startsWith("queue_") || f.startsWith("wait_") || f.startsWith("nbr_queue_") || f === "elapsed_green");
  const vector = useMemo(
    () =>
      featureNames.map((f) => {
        if (f.startsWith("phase_")) return ["phase_NS_through", "phase_NS_left", "phase_EW_through", "phase_EW_left"].indexOf(f) === phase ? 1 : 0;
        if (f === "can_switch") return 1;
        return x[f] ?? 0;
      }),
    [featureNames, x, phase],
  );

  useEffect(() => {
    if (timer.current) clearTimeout(timer.current);
    timer.current = setTimeout(() => {
      explain(method, agent, vector, false, undefined, live)
        .then((r) => {
          setScores(r.scores);
          setErr(null);
        })
        .catch((e) => setErr(String(e)));
    }, 120);
    setFull(null);
  }, [vector, method, agent, live]);

  const runShap = async () => {
    setBusy(true);
    try {
      setFull(await explain(method, agent, vector, true, phase, live));
    } catch (e) {
      setErr(String(e));
    } finally {
      setBusy(false);
    }
  };

  const best = scores ? scores.indexOf(Math.max(...scores)) : -1;
  const phases = ["NS_through", "NS_left", "EW_through", "EW_left"];

  return (
    <Panel className="h-full">
      <PanelHeader title="What-if lab" hint="Change the traffic state and watch the trained policy react" right={<Flask size={20} className="text-muted" />} />
        <div className="flex flex-col gap-4 p-4 sm:gap-5 sm:p-5">
          {!live && (
            <p className="flex items-start gap-2 rounded-xl bg-surface-2 px-3 py-2 text-xs leading-relaxed text-muted">
              <Cpu size={15} className="mt-px shrink-0 text-accent" />
              The trained network runs in your browser. SHAP is a sampled estimate against the same background as the backend.
            </p>
          )}
          <div className="flex flex-wrap gap-3">
            <Segmented size="sm" value={agent} onChange={setAgent} options={agents.map((a) => ({ value: a, label: `J${a}` }))} />
            <Segmented size="sm" value={String(phase)} onChange={(v) => setPhase(Number(v))} options={phases.map((p, i) => ({ value: String(i), label: PHASE_LABEL[p] }))} />
          </div>
          <div className="grid gap-x-6 gap-y-3 sm:grid-cols-2">
            {sliders.map((f) => (
              <label key={f} className="flex flex-col gap-1">
                <span className="flex justify-between text-xs">
                  <span className="text-muted">{FEATURE_LABEL(f)}</span>
                  <span className="font-mono tabular-nums">{x[f].toFixed(2)}</span>
                </span>
                <input type="range" min={0} max={1} step={0.01} value={x[f]} onChange={(e) => setX((p) => ({ ...p, [f]: Number(e.target.value) }))} />
              </label>
            ))}
          </div>
          <div className="rounded-xl bg-surface-2 p-4">
            <p className="mb-3 text-xs text-muted">Policy output for this state</p>
            {scores ? (
              <div className="flex flex-col gap-1.5">
                {scores.map((s, i) => (
                  <div key={i} className="grid grid-cols-[6.5rem_1fr_3.5rem] items-center gap-2 text-xs">
                    <span className={cx(i === best ? "font-semibold" : "text-muted")}>{PHASE_LABEL[phases[i]]}</span>
                    <div className="h-2 rounded-full bg-surface">
                      <div
                        className="h-2 rounded-full transition-all duration-200"
                        style={{
                          width: `${method === "MAPPO" ? Math.max(s * 100, 2) : Math.max(((s - Math.min(...scores)) / (Math.max(...scores) - Math.min(...scores) || 1)) * 100, 2)}%`,
                          background: i === best ? "var(--accent)" : "var(--faint)",
                        }}
                      />
                    </div>
                    <span className="text-right font-mono tabular-nums text-muted">{s.toFixed(2)}</span>
                  </div>
                ))}
              </div>
            ) : (
              <Skeleton className="h-20" />
            )}
          </div>
          <Button variant="outline" onClick={runShap} disabled={busy}>
            <Sparkle size={16} weight="fill" className="text-accent" />
            {busy ? "Computing SHAP" : "Explain this decision"}
          </Button>
          {full && (
            <div className="flex flex-col gap-3">
              <p className="text-sm leading-relaxed">
                <ExplanationText>{full.text}</ExplanationText>
              </p>
              <ShapBars shap={full.shap} top={6} />
              {full.counterfactual && <p className="rounded-[10px] bg-accent-soft p-3 text-xs text-accent-text">
                <ExplanationText>{full.counterfactual.text}</ExplanationText>
              </p>}
            </div>
          )}
          {err && <p className="text-xs text-rose-500">{err}</p>}
        </div>
    </Panel>
  );
}
