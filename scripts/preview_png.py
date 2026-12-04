"""Render the SVGs in output files to PNGs, named by job id, for a quick look.

Usage (from the repo root):
    python scripts/preview_png.py                                  # every outputs/*.jsonl
    python scripts/preview_png.py outputs/open__Qwen_Qwen3.5-9B.jsonl
    python scripts/preview_png.py outputs/open__Qwen_Qwen3.5-9B.jsonl --only P1

Writes previews/<output file name>/<job_id>.png and .svg, plus index.html, a grid of every job with its
status. Open index.html in a browser. Re-running overwrites.

These previews show which model, problem, wording and prompt made each drawing, so they are NOT blind:
for scoring use the blind renders from validate_render.py. previews/ is not committed.

Needs cairosvg (pip install cairosvg; it needs the Cairo library). An SVG that cairosvg cannot draw
(for example one that refers to an arrowhead it never defines) is listed as failed; its .svg is still
written, and a browser usually draws it.
"""
import argparse
import html
import json
import pathlib
import re

from common import ROOT

try:
    import cairosvg
except ImportError:
    raise SystemExit("cairosvg is not installed: pip install cairosvg")


def with_xmlns(svg):
    if "xmlns=" not in svg:
        svg = svg.replace("<svg", '<svg xmlns="http://www.w3.org/2000/svg"', 1)
    return svg


def explain(svg, e):
    """A short reason why cairosvg could not draw this SVG."""
    undefined = set(re.findall(r"url\(#([^)\s\"']+)\)", svg)) - set(re.findall(r'\bid="([^"]+)"', svg))
    if "ParseError" in type(e).__name__:
        return f"invalid XML, a browser cannot draw it either ({e})"
    if undefined:
        return (f"refers to undefined id(s) {', '.join(sorted(undefined))} (e.g. an arrowhead); "
                f"a browser draws it without them")
    return f"{type(e).__name__}: {e}"


def render_file(path, out_root, only=None, width=800):
    """Render one .jsonl file. Returns (rendered, failed, without_svg)."""
    records = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    # a job may have an errored record and a later good one: keep the last record of each job
    latest = {}
    for r in records:
        if not only or r["problem_id"] == only:
            latest[r["job_id"]] = r
    out = out_root / path.stem
    out.mkdir(parents=True, exist_ok=True)

    cards, counts = [], {"ok": 0, "failed": 0, "no svg": 0}
    for job_id, r in latest.items():
        name = html.escape(job_id)
        if not r.get("svg"):
            why = r.get("error") or ("cut off at the token limit" if r.get("truncated") else "no <svg> in reply")
            counts["no svg"] += 1
            print(f"  no svg   {job_id}: {why[:80]}")
            body = f'<div class="bad">{html.escape(why[:200])}</div>'
        else:
            svg = with_xmlns(r["svg"])
            (out / f"{job_id}.svg").write_text(svg, encoding="utf-8")
            try:
                cairosvg.svg2png(bytestring=svg.encode("utf-8"), write_to=str(out / f"{job_id}.png"),
                                 output_width=width, background_color="white")
                counts["ok"] += 1
                body = f'<img src="{name}.png">'
            except Exception as e:
                counts["failed"] += 1
                msg = explain(svg, e)
                print(f"  failed   {job_id}: {msg[:120]}")
                body = (f'<div class="bad">PNG failed: {html.escape(msg[:200])}</div>'
                        f'<img src="{name}.svg" title="browser rendering of the SVG">')
        flag = " · CUT OFF" if r.get("truncated") else ""
        cards.append(f'<figure><figcaption>{name}{flag}</figcaption>{body}</figure>')

    title = html.escape(path.stem + (f" ({only})" if only else ""))
    summary = " · ".join(f"{v} {k}" for k, v in counts.items())
    (out / "index.html").write_text(f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>{title}</title><style>
body{{font:14px system-ui,sans-serif;margin:20px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:12px}}
figure{{margin:0;border:1px solid #ccc;padding:6px;text-align:center}}
figcaption{{font:12px monospace;margin-bottom:4px}}
img{{max-width:100%;max-height:300px;background:#fff}}
.bad{{color:#b00;font-size:12px}}
</style></head><body><h1>{title}</h1><p>{summary}</p><div class="grid">{"".join(cards)}</div></body></html>
""", encoding="utf-8")
    print(f"{path.name}: {summary} -> {out / 'index.html'}")
    return counts


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("files", nargs="*", type=pathlib.Path, help="output .jsonl files (default: outputs/*.jsonl)")
    ap.add_argument("--only", help="one problem id only, e.g. P1")
    ap.add_argument("--out", type=pathlib.Path, default=ROOT / "previews", help="folder for the previews")
    ap.add_argument("--width", type=int, default=800, help="PNG width in pixels")
    args = ap.parse_args()

    files = args.files or sorted((ROOT / "outputs").glob("*.jsonl"))
    if not files:
        raise SystemExit("no output files found")
    for f in files:
        if not f.exists():
            raise SystemExit(f"no such file: {f}")
        render_file(f, args.out, args.only, args.width)


if __name__ == "__main__":
    main()
