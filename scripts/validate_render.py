"""Check every output parses, render it to PNG under a random blind ID (Dec 10).

Usage:
    pip install lxml cairosvg
    python scripts/validate_render.py

Reads  outputs/*.jsonl
Writes renders/<blind_id>.png               images to score (names reveal nothing)
       scoring/validation.csv               parse/render result per blind ID
       scoring/blind_key.csv                blind ID -> condition. DO NOT OPEN until scoring is done.

cairosvg needs the Cairo library. If it will not install on your computer, run this script
in Kaggle or Google Colab, where it installs with pip.
"""
import csv
import json
import random
import string

from lxml import etree

from common import ROOT

OUT_DIR, RENDER_DIR, SCORE_DIR = ROOT / "outputs", ROOT / "renders", ROOT / "scoring"
KEY = SCORE_DIR / "blind_key.csv"
RENDER_DIR.mkdir(exist_ok=True)
SCORE_DIR.mkdir(exist_ok=True)

try:
    import cairosvg
except (ImportError, OSError):
    cairosvg = None
    print("cairosvg unavailable: parsing only, no PNGs (see the note at the top of this file)")

records = []
for path in sorted(OUT_DIR.glob("*.jsonl")):
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            if not rec.get("error"):
                records.append(rec)

# Keep blind IDs stable across re-runs: reuse the existing key if there is one.
key = {}
if KEY.exists():
    with open(KEY, encoding="utf-8") as f:
        key = {(r["model"], r["job_id"]): r["blind_id"] for r in csv.DictReader(f)}
rng = random.Random()
used = set(key.values())


def new_id():
    while True:
        b = "".join(rng.choices(string.ascii_uppercase + string.digits, k=6))
        if b not in used:
            used.add(b)
            return b


rows_key, rows_val = [], []
for rec in records:
    bid = key.get((rec["model"], rec["job_id"])) or new_id()
    rows_key.append({"blind_id": bid, "model": rec["model"], "job_id": rec["job_id"],
                     "problem_id": rec["problem_id"], "variant": rec["variant"],
                     "regime": rec["regime"], "sample": rec["sample"]})
    svg = rec.get("svg")
    parsed, rendered, err = False, False, ""
    if not svg:
        err = "no <svg> in reply"
    else:
        try:
            etree.fromstring(svg.encode("utf-8"))
            parsed = True
        except etree.XMLSyntaxError as e:
            err = f"XML: {e}"
        if parsed and cairosvg:
            try:
                cairosvg.svg2png(bytestring=svg.encode("utf-8"), write_to=str(RENDER_DIR / f"{bid}.png"),
                                 output_width=800, background_color="white")
                rendered = True
            except Exception as e:
                err = f"render: {type(e).__name__}: {e}"
        (RENDER_DIR / f"{bid}.svg").write_text(svg, encoding="utf-8")
    rows_val.append({"blind_id": bid, "parsed_ok": int(parsed), "rendered_ok": int(rendered),
                     "error": err[:200]})

with open(KEY, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows_key[0]))
    w.writeheader()
    w.writerows(rows_key)
with open(SCORE_DIR / "validation.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows_val[0]))
    w.writeheader()
    w.writerows(sorted(rows_val, key=lambda r: r["blind_id"]))

n = len(rows_val)
print(f"{n} outputs | parsed {sum(r['parsed_ok'] for r in rows_val)} | "
      f"rendered {sum(r['rendered_ok'] for r in rows_val)}")
