import katex from "katex";
import "katex/dist/katex.min.css";
import { Fragment, type ReactNode } from "react";

/** Renders a generated explanation sentence (traffic_rl/xai/explain.py `describe`) with the traffic
 *  quantities as math: "W avg wait ≈ 33 s" -> w̄_W ≈ 33 s, phase codes as readable names. */
const PHASE: Record<string, string> = { NS_through: "N-S through", NS_left: "N-S left", EW_through: "E-W through", EW_left: "E-W left" };
const DIR = "([NSEW])";
const RULES: [RegExp, (m: RegExpMatchArray) => string][] = [
  [new RegExp(`${DIR} neighbour queue ≈ (\\d+) veh/lane`), (m) => String.raw`q^{\text{nbr}}_{${m[1]}} \approx ${m[2]}\ \text{veh/lane}`],
  [new RegExp(`${DIR} queue ≈ (\\d+) veh/lane`), (m) => String.raw`q_{${m[1]}} \approx ${m[2]}\ \text{veh/lane}`],
  [new RegExp(`${DIR} avg wait ≈ (\\d+) s`), (m) => String.raw`\bar{w}_{${m[1]}} \approx ${m[2]}\ \text{s}`],
  [/green running for ≈ (\d+) s/, (m) => String.raw`t_{\text{green}} \approx ${m[1]}\ \text{s}`],
  [/(?<=had instead been )(\d+) (veh\/lane|s)/, (m) => String.raw`${m[1]}\ \text{${m[2]}}`],
];
const ANY = new RegExp([...RULES.map(([r]) => r.source), Object.keys(PHASE).join("|")].map((s) => `(?:${s})`).join("|"), "g");

/** the rule as a whole-string pattern, without the look-behind that only ANY needs */
const whole = (r: RegExp) => new RegExp(`^(?:${r.source.replace("(?<=had instead been )", "")})$`);
const tex = (s: string) => katex.renderToString(s, { throwOnError: false, strict: "ignore" });

export function ExplanationText({ children }: { children: string }) {
  const out: ReactNode[] = [];
  let last = 0;
  for (const m of children.matchAll(ANY)) {
    const i = m.index!;
    out.push(children.slice(last, i));
    const piece = m[0];
    const rule = RULES.map(([r, f]) => [whole(r), f] as const).find(([r]) => r.test(piece));
    if (rule) out.push(<span key={i} className="whitespace-nowrap" dangerouslySetInnerHTML={{ __html: tex(rule[1](piece.match(rule[0])!)) }} />);
    else out.push(<strong key={i} className="font-semibold">{PHASE[piece]}</strong>);
    last = i + piece.length;
  }
  out.push(children.slice(last));
  return <>{out.map((n, k) => (typeof n === "string" ? <Fragment key={`t${k}`}>{n}</Fragment> : n))}</>;
}
