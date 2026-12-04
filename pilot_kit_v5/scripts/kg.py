"""Knowledge-graph context for the KG experiment (see KG_EXPERIMENT.md).

Conditions (the text added to the prompt, just before "Problem:"):
    none          no added text: the original pilot prompts, unchanged
    placebo       true but irrelevant maths facts from the KG's placebo nodes, as long as kg_concepts
    kg_concepts   the problem's linked concepts plus every prerequisite they build on, prerequisites first
    kg_scene      kg_concepts plus the problem's situation as (object | relation | value) facts

Check the blocks before any run:
    python scripts/kg.py --check          # leaks, numbers in generic nodes, lengths
    python scripts/kg.py --show P1        # print all four prompts' added text for one problem
"""
import argparse
import json
import re

from common import ROOT

CONDITIONS = ["none", "placebo", "kg_concepts", "kg_scene"]
HEADER = "Background knowledge from a mathematics knowledge graph (use it if it helps):"


def load_kg():
    return json.loads((ROOT / "kg" / "math_kg.json").read_text(encoding="utf-8"))


def closure(kg, ids):
    """The linked concepts and all their prerequisites, prerequisites first (stable order)."""
    nodes = {c["id"]: c for c in kg["concepts"]}
    order, seen = [], set()

    def visit(i):
        if i in seen:
            return
        seen.add(i)
        for n in nodes[i]["needs"]:
            visit(n)
        order.append(i)

    for i in ids:
        visit(i)
    return [nodes[i] for i in order]


def concept_lines(kg, pid):
    nodes = {c["id"]: c for c in kg["concepts"]}
    lines = []
    for c in closure(kg, kg["problem_links"][pid]):
        needs = ", ".join(nodes[n]["name"] for n in c["needs"])
        lines.append(f"- {c['name']}" + (f" (builds on: {needs})" if needs else "") + f": {c['text']}")
    return lines


def block(condition, pid, kg=None):
    """The text added to the prompt for one condition and problem ('' for none)."""
    kg = kg or load_kg()
    if condition == "none":
        return ""
    concepts = "\n".join([HEADER, "Concepts this problem uses, with the ideas they build on:", *concept_lines(kg, pid)])
    if condition == "kg_concepts":
        return concepts
    if condition == "kg_scene":
        facts = [f"- {o} | {r} | {v}" for o, r, v in kg["scenes"][pid]]
        return concepts + "\n\nThe situation in this problem, as facts (object | relation | value):\n" + "\n".join(facts)
    if condition == "placebo":
        target = len(concepts)
        pl = kg["placebo"]
        start = sorted(kg["problem_links"]).index(pid) * 3          # a different start per problem
        lines = [HEADER, "Concepts this problem uses, with the ideas they build on:"]
        k = 0
        while len("\n".join(lines)) < target and k < 3 * len(pl):
            c = pl[(start + k) % len(pl)]
            line = f"- {c['name']}: {c['text']}"
            if line not in lines:
                lines.append(line)
            k += 1
        return "\n".join(lines)
    raise ValueError(f"unknown condition {condition!r}; choose from {CONDITIONS}")


def add_to_prompt(prompt, condition, pid, kg=None):
    text = block(condition, pid, kg)
    if not text:
        return prompt
    assert "Problem:\n" in prompt, "prompt template must contain 'Problem:' on its own line"
    return prompt.replace("Problem:\n", text + "\n\nProblem:\n", 1)


def check(problems):
    kg = load_kg()
    ok = True
    for c in kg["concepts"] + kg["placebo"]:
        if re.search(r"\d", re.sub(r"\b(180|90)\b", "", c["text"])):   # only angle facts may hold digits
            print(f"NUMBER in generic node {c['id']}: {c['text']}")
            ok = False
        for n in c.get("needs", []):
            if n not in {x["id"] for x in kg["concepts"]}:
                print(f"BROKEN edge {c['id']} -> {n}")
                ok = False
    print(f"{'problem':8}{'kg_concepts':>13}{'placebo':>9}{'kg_scene':>10}   leaks")
    for p in problems:
        pid = p["id"]
        lens = {c: len(block(c, pid, kg)) for c in CONDITIONS[1:]}
        leaks = [(c, f) for c in CONDITIONS[1:] for f in p.get("forbidden", [])
                 if f.lower() in block(c, pid, kg).lower()]
        ratio = lens["placebo"] / lens["kg_concepts"]
        flag = "" if 0.9 <= ratio <= 1.15 else "  LENGTH MISMATCH"
        print(f"{pid:8}{lens['kg_concepts']:>13}{lens['placebo']:>9}{lens['kg_scene']:>10}   {leaks or 'none'}{flag}")
        ok &= not leaks and not flag
    print("ALL KG BLOCKS OK" if ok else "FIX THE PROBLEMS ABOVE")
    return ok


if __name__ == "__main__":
    from common import load_problems
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--show")
    a = ap.parse_args()
    if a.show:
        for c in CONDITIONS[1:]:
            print(f"===== {c} =====\n{block(c, a.show)}\n")
    else:
        check(load_problems())
