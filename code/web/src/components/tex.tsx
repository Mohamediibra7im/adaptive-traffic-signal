import katex from "katex";
import "katex/dist/katex.min.css";

/** LaTeX rendered to HTML on the server (no KaTeX JavaScript reaches the browser). */
const render = (tex: string, display: boolean) => katex.renderToString(tex, { displayMode: display, throwOnError: false, strict: "ignore" });

export function Tex({ children, block = false, className }: { children: string; block?: boolean; className?: string }) {
  const html = render(children, block);
  return block ? <div className={className} dangerouslySetInnerHTML={{ __html: html }} /> : <span className={className} dangerouslySetInnerHTML={{ __html: html }} />;
}

/** Plain text with inline $...$ math. */
export function TexText({ children }: { children: string }) {
  return children.split(/(\$[^$]+\$)/).map((part, i) => (part.startsWith("$") ? <Tex key={i}>{part.slice(1, -1)}</Tex> : part));
}
