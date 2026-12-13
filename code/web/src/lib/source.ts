import { existsSync, readFileSync, statSync } from "node:fs";
import path from "node:path";
import { codeToHtml, type ShikiTransformer } from "shiki";
import { CODE_NOTES } from "./code-notes";
import { TEAM } from "./team";

/** Project root (the folder holding traffic_rl/, main.py and web/). Read at build time to prerender the code pages. */
const ROOT = path.resolve(process.cwd(), "..");

const LANG: Record<string, string> = { ".py": "python", ".tsx": "tsx", ".ts": "typescript", ".xml": "xml", ".md": "markdown", ".json": "json" };

export const langOf = (p: string) => LANG[path.extname(p)];

/** Only files listed on the team pages can be opened, and only text files that exist. */
export function isViewable(p: string) {
  return !!langOf(p) && TEAM.some((m) => m.files.some((f) => f.path === p)) && existsSync(path.join(ROOT, p));
}

export const viewableFiles = () => [...new Set(TEAM.flatMap((m) => m.files.map((f) => f.path)))].filter(isViewable);

export interface Highlight { start: number; end: number; title: string; note: string } // 1-based, inclusive
export interface OutlineItem { line: number; label: string; depth: number }

function highlights(p: string, lines: string[]): Highlight[] {
  return (CODE_NOTES[p] ?? [])
    .map((n) => {
      const i = lines.findIndex((l) => l.includes(n.match));
      return i < 0 ? null : { start: i + 1, end: Math.min(lines.length, i + Math.max(1, n.lines)), title: n.title, note: n.note };
    })
    .filter((h): h is Highlight => h !== null)
    .sort((a, b) => a.start - b.start);
}

function outline(lang: string, lines: string[]): OutlineItem[] {
  const out: OutlineItem[] = [];
  lines.forEach((l, i) => {
    let m: RegExpMatchArray | null = null;
    if (lang === "python" && (m = l.match(/^(\s*)(?:async\s+)?(def|class)\s+(\w+)/))) out.push({ line: i + 1, label: m[3], depth: m[1].length ? 1 : 0 });
    else if ((lang === "tsx" || lang === "typescript") && (m = l.match(/^(?:export\s+)?(?:default\s+)?(?:async\s+)?(?:function|const|class|interface|type)\s+(\w+)/)))
      out.push({ line: i + 1, label: m[1], depth: 0 });
    else if (lang === "markdown" && (m = l.match(/^(#{1,3})\s+(.+)/))) out.push({ line: i + 1, label: m[2], depth: m[1].length - 1 });
  });
  return out;
}

async function highlight(code: string, lang: string, hl: Highlight[]) {
  "use cache";
  const transformer: ShikiTransformer = {
    line(node, n) {
      node.properties.id = `L${n}`;
      const h = hl.findIndex((x) => n >= x.start && n <= x.end);
      if (h >= 0) {
        this.addClassToHast(node, "hl");
        if (n === hl[h].start) this.addClassToHast(node, "hl-start");
        if (n === hl[h].end) this.addClassToHast(node, "hl-end");
        node.properties["data-note"] = String(h + 1);
      }
    },
  };
  return codeToHtml(code, { lang, themes: { light: "github-light", dark: "github-dark-dimmed" }, defaultColor: false, transformers: [transformer] });
}

export async function loadSource(p: string) {
  const file = path.join(ROOT, p);
  const code = readFileSync(file, "utf8").replace(/\n$/, "");
  const lines = code.split("\n");
  const lang = langOf(p);
  const hl = highlights(p, lines);
  return {
    path: p,
    name: path.basename(p),
    lang,
    lines: lines.length,
    bytes: statSync(file).size,
    highlights: hl,
    outline: outline(lang, lines),
    html: await highlight(code, lang, hl),
    code,
  };
}
