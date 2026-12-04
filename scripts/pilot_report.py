"""Capability report for the pilot: every model's SVG outputs -> poster-ready numbers and figures.

Usage:
    pip install lxml cairosvg svgelements matplotlib pillow
    python scripts/pilot_report.py                 # all outputs/*.jsonl
    python scripts/pilot_report.py --hand scoring/scoring_sheet.csv   # add blind hand scores when done

Reads  outputs/*.jsonl  (one file per model, from run_claude.py, run_gemini.py or the Kaggle script)
Writes results/report_rows.csv        one row per diagram: status, checks, error codes, tokens
       results/capability.csv         per model x prompt x wording: rates with 95% Wilson intervals
       results/poster_chart.csv       the poster's bar chart data (read by pgfplots)
       results/poster_errors.csv      the poster's error-profile data
       results/poster_numbers.tex     \newcommand lines for the poster's text
       results/summary.md             tables for you and your supervisor
       results/fig_capability.png     where each model drops out: renders -> tagged -> oriented -> correct
       results/fig_correct.png        correct rate by model, prompt and wording
       results/contact/<P>_<model>.png  every render of a problem, framed by verdict, to pick poster examples

"Correct" means GEOMETRICALLY correct: every geometry check passes (orientation, level,
containment, proportions including the tank's shape) and the SVG renders. Missing labels (D3)
and answer leaks (G) are counted and reported, but do not change it.

Scoring here is AUTOMATIC (scripts/auto_check.py's geometry checks). It is the pilot's working
score. The proposal's primary outcome is the blind hand score; once you have it, pass --hand and
the report adds checker-vs-human agreement (Cohen's kappa).
"""
import argparse
import csv
import io
import json
import math
import re
from collections import Counter, defaultdict

from common import ROOT, load_problems
from auto_check import role_shapes, run_check, svg_text_content, leaked

OUT, RES = ROOT / "outputs", ROOT / "results"

# ---------- error codes (proposal Figure 9) ----------
# C = comprehension (misread the words), D = drawing (understood, misdrawn), G = gives answer away
CODE_OF_CHECK = {"narrow_end": "C1", "reaches": "C4", "contained": "D2", "labels_present": "D3",
                 "aspect_ratio": "D1", "height_ratio": "D1", "gap_ratio": "D1"}
CODE_NAMES = {"C1": "C1 flipped orientation", "C2": "C2 wrong reference point",
              "C3": "C3 object missing or untagged", "C4": "C4 wrong relation",
              "D1": "D1 proportions off", "D2": "D2 water outside", "D3": "D3 labels missing",
              "D4": "D4 invalid SVG", "G": "G gives answer away"}

PRETTY = [(r"claude-sonnet-5-5", "Claude Sonnet 5.5"), (r"claude-opus-5-5", "Claude Opus 5.5"),
          (r"gemini-3\.8-flash", "Gemini 3.8 Flash"), (r"gemini-3-flash", "Gemini 3 Flash"),
          (r"gemma-4-31b", "Gemma 4 31B"), (r"gemma-4-12b", "Gemma 4 12B"),
          (r"qwen3\.5-9b", "Qwen3.5 9B"), (r"qwen3\.5-27b", "Qwen3.5 27B")]


def pretty(model):
    for pat, name in PRETTY:
        if re.search(pat, model, re.I):
            return name
    return model.split("/")[-1]


def short(name):
    """Macro-safe short tag: letters only (LaTeX command names cannot hold digits)."""
    words = {"0": "Zero", "1": "One", "2": "Two", "3": "Three", "4": "Four", "5": "Five",
             "6": "Six", "7": "Seven", "8": "Eight", "9": "Nine"}
    return "".join(words.get(c, c) for c in re.sub(r"[^A-Za-z0-9]", "", name))


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def mcnemar_exact(b, c):
    """Two-sided exact McNemar p for discordant counts b and c."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def truncated(rec):
    if rec.get("truncated"):
        return True
    reason = str(rec.get("stop_reason") or rec.get("finish_reason") or "").upper()
    return "MAX_TOKENS" in reason or reason == "LENGTH"


def renders(svg):
    """(renders as written, png bytes of a tolerant render for viewing)."""
    try:
        import cairosvg
    except (ImportError, OSError):
        return None, None
    ok = True
    try:
        png = cairosvg.svg2png(bytestring=svg.encode(), output_width=360, background_color="white")
    except Exception:
        ok, png = False, None
        clean = re.sub(r'marker-(?:start|mid|end)="url\(#[^)]*\)"', "", svg)
        clean = re.sub(r'(\s[\w:-]+="[^"]*")(?=[^>]*\1)', "", clean)  # duplicate attributes
        try:
            png = cairosvg.svg2png(bytestring=clean.encode(), output_width=360, background_color="white")
        except Exception:
            pass
    return ok, png


def score(rec, prob):
    """One output -> dict of status, checks and codes."""
    row = {"status": "ok", "renders": "", "tags_complete": 0, "oriented": "", "correct": 0,
           "codes": "", "failed_checks": "", "notes": "", "png": None}
    svg = rec.get("svg")
    if rec.get("error") and not svg:
        row["status"] = "api_error"
        return row
    if truncated(rec) and not svg:
        row["status"] = "truncated"          # re-run, never scored (proposal Section 11)
        return row
    if not svg:
        row.update(status="scored", codes="D4", notes="no <svg> in reply")
        return row
    row["status"] = "scored"
    ok_render, png = renders(svg)
    row["renders"] = "" if ok_render is None else int(ok_render)
    row["png"] = png
    text = svg_text_content(svg)
    try:
        roles = role_shapes(svg)
    except Exception as e:
        row.update(codes="D4", notes=f"parse error {type(e).__name__}")
        return row
    codes, failed, notes = set(), [], []
    if ok_render is False:
        codes.add("D4")
    tags = [c for c in prob["checks"] if c["type"] == "exists"]
    row["tags_complete"] = int(all(c["role"] in roles for c in tags))
    for chk in prob["checks"]:
        ok, note = run_check(chk, roles, text)
        ok = None if ok is None else bool(ok)
        if note:
            notes.append(f"{chk['id']}: {note}")
        if chk["type"] == "narrow_end":
            row["oriented"] = "" if ok is None else int(ok)
        if ok:
            continue
        if chk["type"] == "labels_present":
            codes.add("D3")          # reported, but labels are not geometry: no effect on `correct`
            continue
        failed.append(chk["id"])     # every geometric check counts, shape (aspect) included: D1
        if ok is None or chk["type"] == "exists":
            codes.add("C3")
        elif chk["type"] == "level_ratio":
            # water level measured from the wrong end = C2, otherwise a proportion error
            m = re.search(r"observed ([\d.]+)", note or "")
            exp = chk["expected"]
            if m and exp < 1 and abs(float(m.group(1)) - (1 - exp)) / (1 - exp) <= chk["tol"]:
                codes.add("C2")
            else:
                codes.add("D1")
        else:
            codes.add(CODE_OF_CHECK.get(chk["type"], "D1"))
    if leaked(text, prob.get("forbidden", [])):
        codes.add("G")
    row["correct"] = int(not failed and "D4" not in codes)   # geometric correctness; G and D3 reported apart
    row.update(codes=";".join(sorted(codes)), failed_checks=";".join(failed), notes=" | ".join(notes))
    return row


def load_records(out_dir):
    recs = []
    for path in sorted(out_dir.glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                recs.append(json.loads(line))
    # keep the last record per (model, job): re-runs replace truncated or failed ones
    last = {}
    for r in recs:
        last[(r["model"], r["job_id"])] = r
    return list(last.values())


def contact_sheets(rows, problems):
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return
    folder = RES / "contact"
    folder.mkdir(exist_ok=True)
    groups = defaultdict(list)
    for r in rows:
        if r["png"]:
            groups[(r["problem_id"], r["model_name"])].append(r)
    for (pid, model), items in groups.items():
        items.sort(key=lambda r: (r["regime"], r["variant"], int(r["sample"])))
        cell, pad, head = 240, 10, 34
        cols = 6
        nrows = math.ceil(len(items) / cols)
        sheet = Image.new("RGB", (cols * (cell + pad) + pad, nrows * (cell + head + pad) + pad + 30), "white")
        d = ImageDraw.Draw(sheet)
        d.text((pad, 8), f"{pid} - {model}   (blue frame = correct, orange = wrong)", fill="black")
        for i, r in enumerate(items):
            im = Image.open(io.BytesIO(r["png"])).convert("RGB")
            im.thumbnail((cell - 8, cell - 8))
            x = pad + (i % cols) * (cell + pad)
            y = 30 + pad + (i // cols) * (cell + head + pad)
            colour = (29, 78, 216) if r["correct"] else (194, 65, 12)
            d.rectangle([x, y, x + cell, y + cell], outline=colour, width=4)
            sheet.paste(im, (x + 4 + (cell - 8 - im.width) // 2, y + 4 + (cell - 8 - im.height) // 2))
            label = f"{r['variant']} {'plan' if r['regime'] == 'planning_cot' else 'zero-shot'} s{r['sample']}"
            d.text((x, y + cell + 4), label, fill="black")
            d.text((x, y + cell + 18), r["codes"] or "correct", fill=colour)
        sheet.save(folder / f"{pid}_{short(model)}.png")


def figures(cap, rows, models):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib missing: no figures")
        return
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 400,
                         "savefig.bbox": "tight", "axes.titlelocation": "left"})
    dense_c, plain_c = "#C2410C", "#1D4ED8"

    # 1. correct rate by model x prompt x wording, with 95% intervals
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    xs, labels = [], []
    pos = 0
    for m in models:
        for reg, regname in (("zero_shot", "zero-shot"), ("planning_cot", "planning")):
            for j, (var, col) in enumerate((("dense", dense_c), ("plain", plain_c))):
                c = cap.get((m, reg, var))
                if not c or c["n"] == 0:
                    continue
                p, lo, hi = c["correct"] / c["n"], c["lo"], c["hi"]
                x = pos + (j - 0.5) * 0.36
                ax.bar(x, 100 * p, width=0.34, color=col, hatch="" if var == "dense" else "///",
                       edgecolor="white", linewidth=0, label=None)
                ax.errorbar(x, 100 * p, yerr=[[100 * (p - lo)], [100 * (hi - p)]], color="#333333",
                            lw=0.8, capsize=2)
                if p == 0:
                    ax.plot(x, 0.6, "_", color=col, ms=8, mew=2)
            xs.append(pos)
            labels.append(f"{m}\n{regname}")
            pos += 1
    ax.set_xticks(xs, labels)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Geometrically correct (%)")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=dense_c, label="Dense wording"),
                       Patch(facecolor=plain_c, hatch="///", edgecolor="white", label="Plain wording")],
              loc="upper left")
    n_cell = max((c["n"] for c in cap.values()), default=0)
    ax.set_title(f"Planning first raises correctness for every model (bars: 95% intervals; up to {n_cell} diagrams per bar)")
    fig.savefig(RES / "fig_correct.png")
    plt.close(fig)

    # 2. capability ladder: how far each model's diagrams get
    stages = [("returned", "SVG returned"), ("renders", "Renders"), ("tags_complete", "Parts tagged"),
              ("oriented_ok", "Orientation right*"), ("correct", "Fully correct")]
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    width = 0.8 / max(1, len(models))
    greys = ["#1D4ED8", "#C2410C", "#0F766E", "#7C3AED", "#A16207", "#475569"]
    for i, m in enumerate(models):
        mr = [r for r in rows if r["model_name"] == m and r["status"] == "scored"]
        n = len(mr)
        vals = []
        for key, _ in stages:
            if key == "returned":
                k = sum(1 for r in mr if r["codes"] != "D4" or "no <svg>" not in r["notes"])
            elif key == "oriented_ok":
                sub = [r for r in mr if r["oriented"] != ""]
                vals.append(100 * sum(r["oriented"] for r in sub) / len(sub) if sub else float("nan"))
                continue
            elif key == "renders":
                k = sum(1 for r in mr if r["renders"] == 1)
            else:
                k = sum(int(r[key]) for r in mr)
            vals.append(100 * k / n if n else float("nan"))
        ax.bar([s + (i - (len(models) - 1) / 2) * width for s in range(len(stages))], vals,
               width=width * 0.92, color=greys[i % len(greys)], label=f"{m} (n={n})")
    ax.set_xticks(range(len(stages)), [s for _, s in stages])
    ax.set_ylim(0, 105)
    ax.set_ylabel("Diagrams (%)")
    ax.legend(loc="upper right", ncol=1)
    ax.set_title("Most diagrams render and are tagged; far fewer are geometrically correct")
    fig.text(0.0, -0.04, "*Orientation: tank and trough problems (P1, P2, P4) only.", fontsize=7)
    fig.savefig(RES / "fig_capability.png")
    plt.close(fig)


STYLE = {"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
         "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
         "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 400,
         "savefig.bbox": "tight", "axes.titlelocation": "left"}


def kg_figure(scored_all, conds):
    """Correct rate by condition, one panel per prompt type, dense vs plain, pooled over models."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Patch
    except ImportError:
        return
    plt.rcParams.update(STYLE)
    names = {"none": "No KG", "placebo": "Placebo\n(same length)", "kg_concepts": "KG\nconcepts",
             "kg_scene": "KG concepts\n+ scene"}
    dense_c, plain_c = "#C2410C", "#1D4ED8"
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True, gridspec_kw={"wspace": 0.06})
    for ax, (reg, title) in zip(axes, (("zero_shot", "Zero-shot prompt"), ("planning_cot", "Planning prompt"))):
        ax.set_title(title)
        for i, cond in enumerate(conds):
            for j, (var, col) in enumerate((("dense", dense_c), ("plain", plain_c))):
                sub = [r for r in scored_all if (r["condition"], r["regime"], r["variant"]) == (cond, reg, var)
                       and not r["stale_prompt"]]
                if not sub:
                    continue
                k, n = sum(r["correct"] for r in sub), len(sub)
                lo, hi = wilson(k, n)
                p = k / n
                x = i + (j - 0.5) * 0.38
                ax.bar(x, 100 * p, width=0.36, color=col, hatch="" if var == "dense" else "///",
                       edgecolor="white", linewidth=0)
                ax.errorbar(x, 100 * p, yerr=[[100 * (p - lo)], [100 * (hi - p)]], color="#333333", lw=0.8, capsize=2)
                if p == 0:
                    ax.plot(x, 0.6, "_", color=col, ms=8, mew=2)
        ax.set_xticks(range(len(conds)), [names[c] for c in conds])
        ax.set_title(title)
        ax.set_ylim(0, 100)
    axes[0].set_ylabel("Geometrically correct (%)")
    axes[0].legend(handles=[Patch(color=dense_c, label="Dense wording"),
                            Patch(facecolor=plain_c, hatch="///", edgecolor="white", label="Plain wording")],
                   loc="upper right")
    n_models = len({r["model_name"] for r in scored_all})
    fig.text(0.0, -0.06, f"{n_models} models pooled; bars show 95% Wilson intervals. "
             "Placebo: irrelevant maths facts, as long as the KG concepts text.", fontsize=7)
    fig.savefig(RES / "fig_kg.png")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hand", help="blind hand-scoring sheet, to add checker-vs-human agreement")
    ap.add_argument("--outputs", default=str(OUT), help="folder of model output files (default outputs/)")
    args = ap.parse_args()
    import pathlib
    from common import jobs as all_jobs, sha
    RES.mkdir(exist_ok=True)
    problems = {p["id"]: p for p in load_problems()}
    recs = load_records(pathlib.Path(args.outputs))
    current_sha = {j["job_id"]: sha(j["prompt"]) for j in all_jobs(list(problems.values()), "all")}
    if not recs:
        raise SystemExit("no outputs/*.jsonl found")

    rows = []
    for rec in recs:
        prob = problems.get(rec["problem_id"])
        if prob is None:
            continue
        s = score(rec, prob)
        cond = rec.get("condition") or "none"
        stale = int(bool(rec.get("prompt_sha")) and current_sha.get(rec["job_id"]) not in (None, rec["prompt_sha"]))
        rows.append({"model": rec["model"], "model_name": pretty(rec["model"]), "job_id": rec["job_id"],
                     "condition": cond, "stale_prompt": stale,
                     "problem_id": rec["problem_id"], "variant": rec["variant"], "regime": rec["regime"],
                     "sample": rec["sample"], "prompt_sha": rec.get("prompt_sha", ""),
                     "output_tokens": rec.get("output_tokens") or "",
                     "thinking_tokens": rec.get("thinking_tokens") or "", **s})

    models = sorted({r["model_name"] for r in rows})
    scored_all = [r for r in rows if r["status"] == "scored"]
    scored = [r for r in scored_all if r["condition"] == "none"]     # capability pilot = no-KG prompts

    # per model x prompt x wording
    cap = {}
    for m in models:
        for reg in ("zero_shot", "planning_cot"):
            for var in ("dense", "plain"):
                sub = [r for r in scored if (r["model_name"], r["regime"], r["variant"]) == (m, reg, var)]
                k = sum(r["correct"] for r in sub)
                lo, hi = wilson(k, len(sub))
                cap[(m, reg, var)] = {"n": len(sub), "correct": k, "lo": lo, "hi": hi,
                                      "renders": sum(1 for r in sub if r["renders"] == 1),
                                      "tagged": sum(r["tags_complete"] for r in sub),
                                      "flipped": sum(1 for r in sub if r["oriented"] == 0),
                                      "orient_n": sum(1 for r in sub if r["oriented"] != ""),
                                      "leak": sum(1 for r in sub if "G" in r["codes"].split(";"))}

    with open(RES / "report_rows.csv", "w", newline="", encoding="utf-8") as f:
        keys = [k for k in rows[0] if k != "png"]
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    with open(RES / "capability.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "prompt", "wording", "n", "correct", "correct_pct", "ci_low", "ci_high",
                    "renders_pct", "tagged_pct", "flipped", "orientation_n", "leaks"])
        for (m, reg, var), c in cap.items():
            n = c["n"] or 1
            w.writerow([m, reg, var, c["n"], c["correct"], round(100 * c["correct"] / n, 1),
                        round(100 * c["lo"], 1), round(100 * c["hi"], 1),
                        round(100 * c["renders"] / n, 1), round(100 * c["tagged"] / n, 1),
                        c["flipped"], c["orient_n"], c["leak"]])

    # poster chart (pgfplots): one row per model x prompt, dense and plain columns
    with open(RES / "poster_chart.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["label", "dense", "plain", "n"])
        for m in models:
            for reg, rn in (("zero_shot", "zero-shot"), ("planning_cot", "planning")):
                d, p = cap[(m, reg, "dense")], cap[(m, reg, "plain")]
                if d["n"] + p["n"] == 0:
                    continue
                w.writerow([f"{m}\\\\{rn}", round(100 * d["correct"] / max(1, d["n"])),
                            round(100 * p["correct"] / max(1, p["n"])), d["n"] + p["n"]])

    # error profile over failed diagrams
    failed = [r for r in scored if not r["correct"]]
    err = Counter(c for r in failed for c in r["codes"].split(";") if c)
    with open(RES / "poster_errors.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["code", "label", "count"])
        short_names = {"C1": "C1 flipped", "C2": "C2 wrong reference", "C3": "C3 missing part",
                       "C4": "C4 relation", "D1": "D1 proportion", "D2": "D2 outside",
                       "D3": "D3 labels", "D4": "D4 invalid", "G": "G gives answer"}
        top6 = sorted(err.most_common(6), key=lambda kv: kv[1])   # smallest first: pgfplots draws bottom-up
        for code, cnt in top6:
            w.writerow([code, short_names.get(code, code), cnt])

    # paired dense-plain comparison (same model, prompt, problem, sample)
    by = {(r["model_name"], r["regime"], r["problem_id"], r["sample"], r["variant"]): r for r in scored}
    b = c = fb = fc = 0
    for (m, reg, pid, s, var), r in by.items():
        if var != "dense":
            continue
        q = by.get((m, reg, pid, s, "plain"))
        if not q:
            continue
        b += r["correct"] == 1 and q["correct"] == 0
        c += r["correct"] == 0 and q["correct"] == 1
        if r["oriented"] != "" and q["oriented"] != "" and reg == "zero_shot":
            fb += r["oriented"] == 0 and q["oriented"] == 1
            fc += r["oriented"] == 1 and q["oriented"] == 0
    p_pair, p_flip = mcnemar_exact(b, c), mcnemar_exact(fb, fc)

    zs = [r for r in scored if r["regime"] == "zero_shot"]
    pl = [r for r in scored if r["regime"] == "planning_cot"]
    zsk, plk = sum(r["correct"] for r in zs), sum(r["correct"] for r in pl)
    zsd = [r for r in zs if r["variant"] == "dense" and r["oriented"] != ""]
    zsp = [r for r in zs if r["variant"] == "plain" and r["oriented"] != ""]
    excluded = Counter(r["status"] for r in rows if r["status"] != "scored")

    def pct(k, n):
        return f"{round(100 * k / n)}" if n else "n/a"

    lo_pl, hi_pl = wilson(plk, len(pl))
    lo_zs, hi_zs = wilson(zsk, len(zs))
    top = err.most_common(1)[0] if err else ("-", 0)
    mac = {"PilotModels": str(len(models)), "PilotModelList": ", ".join(models), "PilotN": str(len(scored)),
           "PilotExcluded": str(sum(excluded.values())),
           "PlanCorrect": str(plk), "PlanN": str(len(pl)), "PlanPct": pct(plk, len(pl)),
           "PlanCI": f"{round(100 * lo_pl)}--{round(100 * hi_pl)}" if pl else "n/a",
           "ZSCorrect": str(zsk), "ZSN": str(len(zs)), "ZSPct": pct(zsk, len(zs)),
           "ZSCI": f"{round(100 * lo_zs)}--{round(100 * hi_zs)}" if zs else "n/a",
           "FlipDense": str(sum(1 for r in zsd if r["oriented"] == 0)), "FlipDenseN": str(len(zsd)),
           "FlipPlain": str(sum(1 for r in zsp if r["oriented"] == 0)), "FlipPlainN": str(len(zsp)),
           "FlipP": f"{p_flip:.2f}", "PairDenseOnly": str(b), "PairPlainOnly": str(c), "PairP": f"{p_pair:.2f}",
           "FailedN": str(len(failed)), "TopError": CODE_NAMES.get(top[0], top[0]), "TopErrorN": str(top[1])}
    for m in models:
        for reg, rn in (("zero_shot", "ZS"), ("planning_cot", "Plan")):
            for var, vn in (("dense", "Dense"), ("plain", "Plain")):
                cc = cap[(m, reg, var)]
                mac[f"{short(m)}{rn}{vn}"] = pct(cc["correct"], cc["n"])
    with open(RES / "poster_numbers.tex", "w", encoding="utf-8") as f:
        f.write("% written by scripts/pilot_report.py; \\input this file in poster.tex\n")
        for k, v in mac.items():
            f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")

    # hand scores, if given: checker vs human agreement
    kappa_line = ""
    if args.hand:
        key = {r["blind_id"]: r for r in csv.DictReader(open(ROOT / "scoring" / "blind_key.csv", encoding="utf-8"))}
        hand = list(csv.DictReader(open(args.hand, encoding="utf-8")))
        auto = {(r["model"], r["job_id"]): r["correct"] for r in scored}
        pairs = [(int(h["geometric_correct"]), auto[(key[h["blind_id"]]["model"], key[h["blind_id"]]["job_id"])])
                 for h in hand if h.get("geometric_correct", "").strip() in ("0", "1")
                 and (key[h["blind_id"]]["model"], key[h["blind_id"]]["job_id"]) in auto]
        if pairs:
            n = len(pairs)
            po = sum(a == b2 for a, b2 in pairs) / n
            pa, pb = sum(a for a, _ in pairs) / n, sum(b2 for _, b2 in pairs) / n
            pe = pa * pb + (1 - pa) * (1 - pb)
            kap = (po - pe) / (1 - pe) if pe < 1 else float("nan")
            kappa_line = f"Checker vs blind hand score: agreement {po:.0%}, Cohen's kappa {kap:.2f} (n = {n})."


    # ---------- KG experiment: conditions vs the no-KG baseline ----------
    conds = [c for c in ("none", "placebo", "kg_concepts", "kg_scene")
             if any(r["condition"] == c for r in scored_all)]
    kg_lines, kgmac = [], {}
    if len(conds) <= 1:                       # no KG runs: clear any KG files from an earlier report
        for stale_file in ("kg_compare.csv", "kg_paired.csv", "poster_kg.csv", "fig_kg.png"):
            (RES / stale_file).unlink(missing_ok=True)
    if len(conds) > 1:
        def has(r, letter):
            return any(c.startswith(letter) for c in r["codes"].split(";") if c)
        with open(RES / "kg_compare.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["model", "condition", "prompt", "wording", "n", "correct", "correct_pct", "ci_low",
                        "ci_high", "any_C_error_pct", "any_D_error_pct", "leaks"])
            for m in models + ["All models"]:
                for cond in conds:
                    for reg in ("zero_shot", "planning_cot"):
                        for var in ("dense", "plain", "both"):
                            sub = [r for r in scored_all if r["condition"] == cond and r["regime"] == reg
                                   and (m == "All models" or r["model_name"] == m)
                                   and (var == "both" or r["variant"] == var)]
                            if not sub:
                                continue
                            k, n = sum(r["correct"] for r in sub), len(sub)
                            lo, hi = wilson(k, n)
                            w.writerow([m, cond, reg, var, n, k, round(100 * k / n, 1), round(100 * lo, 1),
                                        round(100 * hi, 1), round(100 * sum(has(r, "C") for r in sub) / n, 1),
                                        round(100 * sum(has(r, "D") for r in sub) / n, 1),
                                        sum("G" in r["codes"].split(";") for r in sub)])
        # paired comparisons: same model, prompt, problem, wording and sample
        idx = {(r["condition"], r["model_name"], r["regime"], r["problem_id"], r["variant"], r["sample"]): r
               for r in scored_all}

        def paired(a, b, var=None):
            """(n pairs, correct only in a, correct only in b, exact McNemar p); stale baselines left out."""
            n = only_a = only_b = 0
            for key, ra in idx.items():
                if key[0] != a or (var and key[4] != var):
                    continue
                rb = idx.get((b,) + key[1:])
                if not rb or ra["stale_prompt"] or rb["stale_prompt"]:
                    continue
                n += 1
                only_a += ra["correct"] and not rb["correct"]
                only_b += rb["correct"] and not ra["correct"]
            return n, only_a, only_b, mcnemar_exact(only_a, only_b)

        kg_lines += ["", "## KG experiment: each condition against the no-KG prompt", "",
                     "Pairs share model, prompt type, problem, wording and sample. "
                     "Gain = (correct only with KG - correct only without) / pairs.", "",
                     "| Comparison | Wording | Pairs | Better with first | Better with second | Net gain | Exact McNemar p |",
                     "| --- | --- | --- | --- | --- | --- | --- |"]
        tests = [(c, "none") for c in conds if c != "none"]
        if "kg_concepts" in conds and "placebo" in conds:
            tests.append(("kg_concepts", "placebo"))
        if "kg_scene" in conds and "kg_concepts" in conds:
            tests.append(("kg_scene", "kg_concepts"))
        with open(RES / "kg_paired.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["first", "second", "wording", "pairs", "only_first", "only_second", "net_gain_pct", "p"])
            for a, b in tests:
                for var in (None, "dense", "plain"):
                    n, oa, ob, p = paired(a, b, var)
                    if not n:
                        continue
                    gain = 100 * (oa - ob) / n
                    w.writerow([a, b, var or "both", n, oa, ob, round(gain, 1), round(p, 3)])
                    kg_lines.append(f"| {a} vs {b} | {var or 'both'} | {n} | {oa} | {ob} | {gain:+.0f} pts | {p:.2f} |")
                    if b == "none":
                        kgmac[f"Gain{short(a.replace('_', ' ').title())}{(var or 'both').title()}"] = f"{gain:+.0f}"
                        if var is None:
                            kgmac[f"P{short(a.replace('_', ' ').title())}"] = f"{p:.2f}"
        kg_lines += ["", "Read the dense and plain rows together: a larger gain for dense than for plain means the KG "
                     "makes up for difficult wording (the KG x wording interaction in KG_EXPERIMENT.md).",
                     "Read placebo vs none first: a gain there comes from a longer prompt, not from knowledge."]
        # poster chart data: pooled over models and prompt types
        with open(RES / "poster_kg.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["label", "dense", "plain", "n"])
            names = {"none": "No KG", "placebo": "Placebo", "kg_concepts": "KG concepts", "kg_scene": "KG + scene"}
            for cond in conds:
                vals = []
                for var in ("dense", "plain"):
                    sub = [r for r in scored_all if r["condition"] == cond and r["variant"] == var
                           and not r["stale_prompt"]]
                    vals.append(round(100 * sum(r["correct"] for r in sub) / len(sub)) if sub else 0)
                w.writerow([names[cond], *vals, sum(1 for r in scored_all if r["condition"] == cond)])
        kg_figure(scored_all, conds)
        with open(RES / "poster_numbers.tex", "a", encoding="utf-8") as f:
            for k, v in kgmac.items():
                f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")

    # summary
    lines = ["# Pilot capability report", "",
             f"{len(scored)} diagrams scored from {len(models)} models; "
             f"{sum(excluded.values())} excluded ({dict(excluded)}), to be re-run, never scored.", "",
             "Scores are automatic geometry checks (scripts/auto_check.py). " + kappa_line, "",
             "## Correct rate by model, prompt and wording", "",
             "| Model | Prompt | Wording | Correct | 95% CI | Renders | Tagged | Flipped |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for (m, reg, var), cc in cap.items():
        if cc["n"] == 0:
            continue
        n = cc["n"]
        lines.append(f"| {m} | {reg} | {var} | {cc['correct']}/{n} ({100 * cc['correct'] / n:.0f}%) | "
                     f"{100 * cc['lo']:.0f}-{100 * cc['hi']:.0f}% | {100 * cc['renders'] / n:.0f}% | "
                     f"{100 * cc['tagged'] / n:.0f}% | {cc['flipped']}/{cc['orient_n']} |")
    lines += ["", "## Headline numbers", "",
              f"- Planning prompt: {plk}/{len(pl)} correct ({pct(plk, len(pl))}%, 95% CI {mac['PlanCI']}%); "
              f"zero-shot: {zsk}/{len(zs)} ({pct(zsk, len(zs))}%, {mac['ZSCI']}%).",
              f"- Zero-shot orientation flips (P1, P2, P4): dense {mac['FlipDense']}/{mac['FlipDenseN']}, "
              f"plain {mac['FlipPlain']}/{mac['FlipPlainN']}; paired exact McNemar p = {mac['FlipP']}.",
              f"- Paired correctness, all prompts: correct only when dense {b}, only when plain {c} "
              f"(exact McNemar p = {mac['PairP']}).",
              f"- Most common error among {len(failed)} failed diagrams: {mac['TopError']} ({mac['TopErrorN']}).", "",
              "## Error profile (failed diagrams; one diagram can carry several codes)", ""]
    lines += [f"- {CODE_NAMES.get(k, k)}: {v}" for k, v in err.most_common()]
    lines += kg_lines
    lines += ["", "This is a pilot: report rates, intervals and paired counts; do not claim significance."]
    (RES / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    contact_sheets(rows, problems)
    figures(cap, rows, models)
    print("\n".join(lines[:4]))
    print(f"-> {RES}")


if __name__ == "__main__":
    main()
