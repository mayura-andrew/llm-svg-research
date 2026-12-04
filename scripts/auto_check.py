"""Automatic geometry and leakage checks from data-role tags (Dec 12).

Usage:
    pip install svgelements lxml
    python scripts/auto_check.py

Reads  renders/<blind_id>.svg, scoring/blind_key.csv (only to know which problem's checks
       apply; nothing about the condition is written out), problems/problems.json
Writes scoring/auto_checks.csv

Check types (set per problem in problems.json):
  exists          an element with this data-role is present
  narrow_end      the shape's narrow end is at the bottom (or top): catches orientation flips
  level_ratio     height of a level line above the container's bottom, as a share of the
                  container's height (e.g. 12 ft of water in an 18 ft tank = 0.667)
  aspect_ratio    width / height of a shape's bounding box (2D cross-sections only)
  labels_present  every given number appears as text in the SVG
  height_ratio    height of role a / height of role b (e.g. a 20 ft pole vs a 10 ft pole = 2)
  gap_ratio       horizontal distance between the centres of roles a and b, divided by the
                  height of role ref (e.g. poles 30 ft apart, tall pole 20 ft = 1.5)
  contained       a level line spans its container at that height (catches water drawn outside)
  reaches         the lowest point of a role sits on a target role (catches a wire that never touches the ground)
Leakage: any 'forbidden' string appears as text in the SVG.

A check is 'NA' when the role it needs is missing; required checks that are NA count as failed.
The script is an aid, not the judge: your blind hand scores are the primary outcome.
"""
import csv
import io
import re

from lxml import etree

from common import ROOT, load_problems

try:
    from svgelements import SVG, Path, Shape, Text
except ImportError:
    raise SystemExit("pip install svgelements")

RENDER_DIR, SCORE_DIR = ROOT / "renders", ROOT / "scoring"


def role_shapes(svg_text):
    """Map data-role -> list of transformed shapes (groups resolved to their children)."""
    doc = SVG.parse(io.StringIO(svg_text), reify=True)
    roles = {}
    for el in doc.elements():
        role = el.values.get("data-role") if hasattr(el, "values") else None
        if role and isinstance(el, Shape) and not isinstance(el, Text):
            roles.setdefault(role, []).append(el)
    return roles


def points_of(shapes, n=200):
    pts = []
    for s in shapes:
        try:
            path = Path(s)
            if path.length() == 0:
                continue
            pts += [path.point(i / n) for i in range(n + 1)]
        except Exception:
            continue
    return [(p.x, p.y) for p in pts if p is not None]


def bbox(points):
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    return min(xs), min(ys), max(xs), max(ys)


def band_width(points, y_lo, y_hi):
    xs = [x for x, y in points if y_lo <= y <= y_hi]
    return (max(xs) - min(xs)) if xs else 0.0


def width_at(points, y):
    """Width of a closed outline at height y, from where its edges cross that line."""
    xs = [x1 + (y - y1) * (x2 - x1) / (y2 - y1)
          for (x1, y1), (x2, y2) in zip(points, points[1:])
          if (y1 - y) * (y2 - y) <= 0 and y1 != y2]
    return (max(xs) - min(xs)) if len(xs) >= 2 else None


def svg_text_content(svg_text):
    try:
        root = etree.fromstring(svg_text.encode("utf-8"))
    except etree.XMLSyntaxError:
        return ""
    parts = []
    for t in root.iter("{*}text"):
        parts.append(" ".join(t.itertext()))
    return " ".join(parts)


def has_number(text, value):
    return re.search(rf"(?<![\d.]){re.escape(value)}(?![\d.])", text) is not None


def run_check(chk, roles, text):
    t = chk["type"]
    if t == "exists":
        return chk["role"] in roles, ""
    if t == "labels_present":
        missing = [v for v in chk["values"] if not has_number(text, v)]
        return not missing, f"missing {missing}" if missing else ""
    if t in ("height_ratio", "gap_ratio"):
        boxes = {}
        for key in ("a", "b", "ref"):
            if key in chk:
                p = points_of(roles.get(chk[key], []))
                if len(p) < 2:
                    return None, f"role {chk[key]} missing or empty"
                boxes[key] = bbox(p)
        if t == "height_ratio":
            ha = boxes["a"][3] - boxes["a"][1]
            hb = boxes["b"][3] - boxes["b"][1]
            if hb <= 0:
                return None, "degenerate shape"
            obs = ha / hb
        else:
            ca = (boxes["a"][0] + boxes["a"][2]) / 2
            cb = (boxes["b"][0] + boxes["b"][2]) / 2
            href = boxes["ref"][3] - boxes["ref"][1]
            if href <= 0:
                return None, "degenerate shape"
            obs = abs(ca - cb) / href
        return abs(obs - chk["expected"]) / chk["expected"] <= chk["tol"], f"observed {obs:.3f}"
    if t == "contained":
        # the level line should span the container exactly: wider = water drawn outside, narrower = floating
        cpts = points_of(roles.get(chk["container"], []), n=4000)
        lpts = points_of(roles.get(chk["level"], []))
        if len(cpts) < 3 or not lpts:
            return None, "role missing or empty"
        ly = sum(p[1] for p in lpts) / len(lpts)
        tw = width_at(cpts, ly)
        if not tw:
            return False, "container has no width at the level line"
        obs = (max(p[0] for p in lpts) - min(p[0] for p in lpts)) / tw
        return abs(obs - 1.0) <= chk["tol"], f"observed {obs:.3f}"
    if t == "reaches":
        # the lowest point of role must sit on target (e.g. the wire must touch the ground)
        p, q = points_of(roles.get(chk["role"], [])), points_of(roles.get(chk["target"], []))
        r = points_of(roles.get(chk["ref"], []))
        if len(p) < 2 or not q or len(r) < 2:
            return None, "role missing or empty"
        gap = abs(max(y for _, y in p) - sum(y for _, y in q) / len(q))
        href = bbox(r)[3] - bbox(r)[1]
        if href <= 0:
            return None, "degenerate shape"
        return gap / href <= chk["tol"], f"gap {gap / href:.3f} of reference height"
    pts = points_of(roles.get(chk.get("role") or chk.get("container"), []))
    if len(pts) < 3:
        return None, "role missing or empty"
    x0, y0, x1, y1 = bbox(pts)
    w, h = x1 - x0, y1 - y0
    if h <= 0 or w <= 0:
        return None, "degenerate shape"
    if t == "narrow_end":
        bottom = band_width(pts, y1 - 0.08 * h, y1)      # SVG y grows downward
        top = band_width(pts, y0, y0 + 0.08 * h)
        narrow_bottom = bottom < 0.5 * top
        ok = narrow_bottom if chk["end"] == "bottom" else (top < 0.5 * bottom)
        return ok, f"top width {top:.1f}, bottom width {bottom:.1f}"
    if t == "aspect_ratio":
        obs = w / h
        return abs(obs - chk["expected"]) / chk["expected"] <= chk["tol"], f"observed {obs:.3f}"
    if t == "level_ratio":
        lpts = points_of(roles.get(chk["level"], []))
        if not lpts:
            return None, "level role missing"
        ly = sum(p[1] for p in lpts) / len(lpts)
        obs = (y1 - ly) / h if chk["from"] == "bottom" else (ly - y0) / h
        return abs(obs - chk["expected"]) / chk["expected"] <= chk["tol"], f"observed {obs:.3f}"
    return None, f"unknown check type {t}"


def leaked(text, forbidden):
    low = text.lower()
    hits = []
    for f in forbidden:
        if re.fullmatch(r"[\d.,\s]+", f):
            if has_number(text, f):
                hits.append(f)
        elif f.lower() in low:
            hits.append(f)
    return hits


def main():
    problems = {p["id"]: p for p in load_problems()}
    with open(SCORE_DIR / "blind_key.csv", encoding="utf-8") as f:
        key = list(csv.DictReader(f))
    rows = []
    for k in key:
        bid, prob = k["blind_id"], problems.get(k["problem_id"])
        svg_path = RENDER_DIR / f"{bid}.svg"
        row = {"blind_id": bid, "auto_geometric_ok": 0, "auto_leak": 0, "failed": "", "notes": ""}
        if not svg_path.exists() or prob is None:
            row["notes"] = "no svg"
            rows.append(row)
            continue
        svg = svg_path.read_text(encoding="utf-8")
        text = svg_text_content(svg)
        try:
            roles = role_shapes(svg)
        except Exception as e:
            roles = {}
            row["notes"] = f"parse: {type(e).__name__}"
        failed, notes = [], []
        for chk in prob["checks"]:
            ok, note = run_check(chk, roles, text)
            ok = None if ok is None else bool(ok)      # numpy bools -> plain bools
            required = chk.get("required", True)
            if not ok and required:
                failed.append(chk["id"])
            if note:
                notes.append(f"{chk['id']}: {note}")
        hits = leaked(text, prob["forbidden"])
        row.update(auto_geometric_ok=int(not failed), auto_leak=int(bool(hits)),
                   failed=";".join(failed),
                   notes=(row["notes"] + " | " if row["notes"] else "") + " | ".join(notes)
                   + (f" | leak: {hits}" if hits else ""))
        rows.append(row)
    rows.sort(key=lambda r: r["blind_id"])
    with open(SCORE_DIR / "auto_checks.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} checked | auto geometric OK {sum(r['auto_geometric_ok'] for r in rows)} | "
          f"leaks {sum(r['auto_leak'] for r in rows)} -> scoring/auto_checks.csv")


if __name__ == "__main__":
    main()
