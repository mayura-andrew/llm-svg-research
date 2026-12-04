"""Un-blind and compute the pilot results (Dec 13). Run only after every row is hand-scored.

Usage:  python scripts/analyze.py
Writes  results/pilot_summary.md     tables for you and your supervisor
        results/poster_numbers.tex   four lines to paste into the poster's PILOT RESULTS section

Primary outcome: geometric_correct (your blind hand score).
With 30 outputs per cell this is a pilot: report percentages with 95% intervals and the paired
counts. Do not claim significance from it; it tells you whether the full study is worth running
and how big the effect might be.
"""
import csv
import math
from collections import defaultdict

from common import ROOT

S, R = ROOT / "scoring", ROOT / "results"
R.mkdir(exist_ok=True)


def read(name):
    with open(S / name, encoding="utf-8") as f:
        return {r["blind_id"]: r for r in csv.DictReader(f)}


key, hand = read("blind_key.csv"), read("scoring_sheet.csv")
val = read("validation.csv")
auto = read("auto_checks.csv") if (S / "auto_checks.csv").exists() else {}

missing = [b for b, r in hand.items() if r["geometric_correct"].strip() == ""]
if missing:
    raise SystemExit(f"{len(missing)} rows not scored yet, e.g. {missing[:5]}")


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 2
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def exact_mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


rows = []
for bid, k in key.items():
    h = hand[bid]
    rows.append({**k, "blind_id": bid, "y": int(h["geometric_correct"]), "leak": int(h["answer_leak"] or 0),
                 "parsed": int(val.get(bid, {}).get("parsed_ok", 0)),
                 "auto": auto.get(bid, {}).get("auto_geometric_ok")})

lines = ["# Pilot results", ""]
odd = [r["blind_id"] for r in rows if r["y"] == 1 and r["parsed"] == 0]
if odd:
    print(f"WARNING: {len(odd)} outputs that did not parse are scored correct: {odd}. Re-check them.")
    lines += [f"**Check:** {len(odd)} unparsed outputs scored correct: {', '.join(odd)}", ""]


def table(title, keyfn, subset):
    cells = defaultdict(list)
    for r in subset:
        cells[keyfn(r)].append(r)
    out = [f"## {title}", "", "| condition | n | valid SVG | geometrically correct | 95% CI | answer leak |",
           "|---|---|---|---|---|---|"]
    for c in sorted(cells):
        g = cells[c]
        n, k = len(g), sum(r["y"] for r in g)
        lo, hi = wilson(k, n)
        out.append(f"| {c} | {n} | {sum(r['parsed'] for r in g)} | {k} ({100*k/n:.0f}%) | "
                   f"{100*lo:.0f}-{100*hi:.0f}% | {sum(r['leak'] for r in g)} |")
    return out + [""]


lines += table("Wording x prompt (all models)", lambda r: f"{r['variant']} / {r['regime']}", rows)
for m in sorted({r["model"] for r in rows}):
    lines += table(f"Model: {m}", lambda r: f"{r['variant']} / {r['regime']}",
                   [r for r in rows if r["model"] == m])

# Paired comparison: the same problem, prompt, model and sample, dense vs plain.
pairs = defaultdict(dict)
for r in rows:
    pairs[(r["model"], r["problem_id"], r["regime"], r["sample"])][r["variant"]] = r["y"]
lines += ["## Paired dense vs plain (same problem, prompt, model, sample)", "",
          "| prompt | pairs | both right | only plain right | only dense right | both wrong | exact McNemar p |",
          "|---|---|---|---|---|---|---|"]
for reg in sorted({r["regime"] for r in rows}):
    ps = [v for k, v in pairs.items() if k[2] == reg and len(v) == 2]
    both = sum(1 for v in ps if v["dense"] and v["plain"])
    onlyp = sum(1 for v in ps if v["plain"] and not v["dense"])
    onlyd = sum(1 for v in ps if v["dense"] and not v["plain"])
    neither = len(ps) - both - onlyp - onlyd
    lines.append(f"| {reg} | {len(ps)} | {both} | {onlyp} | {onlyd} | {neither} | "
                 f"{exact_mcnemar(onlyp, onlyd):.3f} |")
lines += ["", "Pilot sizes are small: read the p-values as a guide for the full study, not as findings.", ""]

# Per problem, to spot a single problem driving the result.
lines += table("Per problem (all models, both prompts)", lambda r: f"{r['problem_id']} / {r['variant']}", rows)

# Error codes.
codes = defaultdict(lambda: defaultdict(int))
for bid, h in hand.items():
    for c in filter(None, (x.strip() for x in h["error_codes"].replace(",", ";").split(";"))):
        codes[c][key[bid]["variant"]] += 1
if codes:
    lines += ["## Error codes", "", "| code | dense | plain |", "|---|---|---|"]
    lines += [f"| {c} | {v.get('dense', 0)} | {v.get('plain', 0)} |" for c, v in sorted(codes.items())]
    lines.append("")

# Script vs hand agreement.
both = [(int(r["auto"]), r["y"]) for r in rows if r["auto"] not in (None, "")]
if both:
    n = len(both)
    agree = sum(a == h for a, h in both) / n
    pa, ph = sum(a for a, _ in both) / n, sum(h for _, h in both) / n
    pe = pa * ph + (1 - pa) * (1 - ph)
    kappa = (agree - pe) / (1 - pe) if pe < 1 else float("nan")
    lines += ["## Auto-check vs your hand score", "", f"Agreement {100*agree:.0f}% on {n} outputs, "
              f"Cohen's kappa {kappa:.2f}. Look at every disagreement before trusting either.", ""]

(R / "pilot_summary.md").write_text("\n".join(lines), encoding="utf-8")


def pct(variant, regime):
    g = [r for r in rows if r["variant"] == variant and r["regime"] == regime]
    return round(100 * sum(r["y"] for r in g) / len(g)) if g else 0


macros = (f"\\newcommand{{\\ZSdense}}{{{pct('dense', 'zero_shot')}}}\n"
          f"\\newcommand{{\\ZSplain}}{{{pct('plain', 'zero_shot')}}}\n"
          f"\\newcommand{{\\CoTdense}}{{{pct('dense', 'planning_cot')}}}\n"
          f"\\newcommand{{\\CoTplain}}{{{pct('plain', 'planning_cot')}}}\n")
(R / "poster_numbers.tex").write_text(macros, encoding="utf-8")
print("\n".join(lines))
print("Poster numbers:\n" + macros)
