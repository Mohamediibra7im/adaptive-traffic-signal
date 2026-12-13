"""Build every PDF (reports + study guides) from the Markdown sources in docs/src.

    python docs/build_pdfs.py            # all documents
    python docs/build_pdfs.py member_3   # only sources whose name contains 'member_3'

Markdown -> HTML (python-markdown) -> PDF (headless Google Chrome, which also shapes Arabic text).
"""
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import markdown

DOCS = Path(__file__).resolve().parent
ROOT = DOCS.parent
SRC = DOCS / "src"
CSS = (DOCS / "style.css").read_text()

# source file -> output pdf (relative to project root)
TARGETS = {
    "phase2_report.md": "Phase 2 - Implementation/Phase2_Implementation_Report.pdf",
    "phase3_final_report.md": "Phase 3 - Final System/Phase3_Final_Report.pdf",
    "team_task_division.md": "Team Study Guides/00_Team_Task_Division_and_System_Overview.pdf",
    "member_1_environment.md": "Team Study Guides/Member_1_Traffic_Environment_and_MDP.pdf",
    "member_2_dqn.md": "Team Study Guides/Member_2_RL_Technique_1_IDQN.pdf",
    "member_3_mappo.md": "Team Study Guides/Member_3_RL_Technique_2_MAPPO.pdf",
    "member_4_mas_baselines_gui.md": "Team Study Guides/Member_4_Multi_Agent_Coordination_Baselines_GUI.pdf",
    "member_5_evaluation.md": "Team Study Guides/Member_5_Evaluation_Experiments_API.pdf",
    "member_6_xai.md": "Team Study Guides/Member_6_Explainable_AI.pdf",
}

CHROME = shutil.which("google-chrome") or shutil.which("chromium") or shutil.which("chrome")


def expand(text: str) -> str:
    """{{file:path}} pastes another file (path relative to the project root), so shared sections and
    generated result tables live in one place and every document picks up the same numbers."""
    def sub(m):
        p = ROOT / m.group(1).strip()
        return expand(p.read_text()) if p.exists() else f"*(missing: {m.group(1)})*"
    return re.sub(r"\{\{file:([^}]+)\}\}", sub, text)


KATEX = ROOT / "code/web/node_modules/katex"


def math(text: str) -> str:
    """Render inline $...$ (outside fenced code) to HTML with the website's KaTeX, so formulas print as maths."""
    parts = re.split(r"(^```.*?^```)", text, flags=re.S | re.M)
    found = [m for i, p in enumerate(parts) if i % 2 == 0 for m in re.findall(r"\$([^$\n]+)\$", p)]
    if not found:
        return text
    js = ("const k=require(process.argv[1]);let s='';process.stdin.on('data',d=>s+=d).on('end',()=>"
          "console.log(JSON.stringify(JSON.parse(s).map(t=>k.renderToString(t,{throwOnError:false,strict:'ignore'})))))")
    html = iter(json.loads(subprocess.run(["node", "-e", js, str(KATEX)], input=json.dumps(found), capture_output=True,
                                          text=True, check=True).stdout))
    for i in range(0, len(parts), 2):
        parts[i] = re.sub(r"\$([^$\n]+)\$", lambda m: next(html), parts[i])
    return "".join(parts)


def keep_small(body: str) -> str:
    """Short tables and code blocks never split across pages; long ones may (the CSS keeps 3+ rows per side)."""
    body = re.sub(r"<table>(.*?)</table>", lambda m: ('<table class="keep">' if m.group(1).count("<tr") <= 8 else "<table>")
                  + m.group(1) + "</table>", body, flags=re.S)
    body = re.sub(r'<div class="codehilite"(.*?)</div>', lambda m: ('<div class="codehilite keep"' if m.group(1).count("\n") <= 28
                  else '<div class="codehilite"') + m.group(1) + "</div>", body, flags=re.S)
    # Q&A cards and callout boxes: whole if short (about 12 lines of text), splittable if long
    out, pos = [], 0
    for m in re.finditer(r'<div class="(qa|box[^"]*)"', body):
        if m.start() < pos:
            continue
        depth, i = 0, m.start()
        for t in re.finditer(r"<div\b|</div>", body[m.start():]):
            depth += 1 if t.group(0) == "<div" else -1
            if depth == 0:
                i = m.start() + t.end()
                break
        text = len(re.sub(r"<[^>]+>", "", body[m.start():i]))
        cls = m.group(1) + (" keep" if text < 1100 else "")
        out += [body[pos:m.start()], f'<div class="{cls}"', body[m.end():i]]
        pos = i
    return "".join(out) + body[pos:]


def build(src: Path, out: Path):
    body = markdown.markdown(math(expand(src.read_text())), extensions=["tables", "fenced_code", "codehilite", "toc", "attr_list", "md_in_html"],
                             extension_configs={"codehilite": {"guess_lang": False, "noclasses": True, "pygments_style": "friendly"}})
    title = src.stem.replace("_", " ").title()
    body = keep_small(body)
    footer = "Intelligent Adaptive Traffic Signal Control  |  " + out.stem.replace("_", " ")
    html = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>{title}</title>
<base href="{ROOT.as_uri()}/"><link rel="stylesheet" href="{(KATEX / "dist/katex.min.css").as_uri()}"><style>{CSS}@page {{ @bottom-left {{ content: "{footer}"; }} }}</style></head><body>{body}</body></html>"""
    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False, encoding="utf-8") as f:
        f.write(html)
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", "--allow-file-access-from-files",
                    f"--print-to-pdf={out}", f"file://{f.name}"], check=True, capture_output=True)
    print(f"  {out.relative_to(ROOT)}")


if __name__ == "__main__":
    assert CHROME, "Google Chrome / Chromium is needed to print the PDFs"
    import results_snapshot  # refresh the shared results section from the CSVs first
    results_snapshot.main()
    flt = sys.argv[1] if len(sys.argv) > 1 else ""
    for name, out in TARGETS.items():
        if flt in name and (SRC / name).exists():
            build(SRC / name, ROOT / out)
