"""Make the blind hand-scoring sheet (Dec 11).

Usage:  python scripts/make_scoring_sheet.py
Writes  scoring/scoring_sheet.csv   one row per output, shuffled, blind IDs only.

Open it in Excel or Google Sheets, open renders/<blind_id>.png next to it, and fill each
column with 1 (yes) or 0 (no) using the rubric in README.md. For outputs that did not render,
open the .svg file in a browser; if there is nothing to see, score geometric_correct = 0.
Will not overwrite a sheet you have started.
"""
import csv
import random

from common import ROOT

SCORE_DIR = ROOT / "scoring"
SHEET = SCORE_DIR / "scoring_sheet.csv"
COLUMNS = ["blind_id", "problem_id", "rendered_ok", "entities_ok", "orientation_ok", "proportions_ok",
           "labels_ok", "clutter_or_overlap", "answer_leak", "geometric_correct", "error_codes", "notes"]

if SHEET.exists():
    raise SystemExit(f"{SHEET} already exists - delete it yourself if you really want a fresh one")

with open(SCORE_DIR / "blind_key.csv", encoding="utf-8") as f:
    key = {r["blind_id"]: r for r in csv.DictReader(f)}
with open(SCORE_DIR / "validation.csv", encoding="utf-8") as f:
    val = {r["blind_id"]: r for r in csv.DictReader(f)}

ids = list(key)
random.shuffle(ids)
with open(SHEET, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(COLUMNS)
    for bid in ids:
        # problem_id is shown because you need the right problem to judge the drawing;
        # it says nothing about the wording, prompt or model.
        w.writerow([bid, key[bid]["problem_id"], val.get(bid, {}).get("rendered_ok", "0")]
                   + [""] * (len(COLUMNS) - 3))
print(f"{len(ids)} rows -> {SHEET}")
