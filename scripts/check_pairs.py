"""Check every dense/plain pair BEFORE running any model (Dec 5).

1. The two wordings must contain exactly the same numbers (the GSM-Symbolic lesson:
   only the language may differ).
2. The plain wording should read more easily (Flesch-Kincaid grade, sentence length),
   computed here without extra downloads.
3. No role description may give away orientation.

Usage:  python scripts/check_pairs.py
"""
import re
import sys

from common import load_problems


GIVEAWAY = ["invert", "upside", "point down", "pointing down", "below", "above", "bottom", "top"]


def numbers(text):
    """The set of distinct numbers in a text (repeating a given number is fine)."""
    return set(re.findall(r"\d+(?:\.\d+)?", text))


def syllables(word):
    """Heuristic English syllable count (vowel groups, silent final e)."""
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return 0
    groups = re.findall(r"[aeiouy]+", w)
    n = len(groups)
    if w.endswith("e") and not w.endswith(("le", "ee")) and n > 1:
        n -= 1
    return max(n, 1)


def fk_grade(text):
    """Flesch-Kincaid grade level, computed here so no extra data downloads are needed."""
    sents = [s for s in re.split(r"[.?!]+\s*", text) if s.strip()]
    words = re.findall(r"[A-Za-z]+", text)
    if not sents or not words:
        return float("nan")
    syl = sum(syllables(w) for w in words)
    return 0.39 * len(words) / len(sents) + 11.8 * syl / len(words) - 15.59


def mean_sentence_len(text):
    sents = [s for s in re.split(r"[.?!]+\s*", text) if s.strip()]
    return sum(len(s.split()) for s in sents) / max(len(sents), 1)


ok = True
print(f"{'id':4} {'numbers match':14} {'FK dense':>9} {'FK plain':>9} {'len dense':>10} {'len plain':>10}")
for p in load_problems():
    nd, npl = numbers(p["dense"]), numbers(p["plain"])
    same = nd == npl
    ok &= same
    fkd, fkp = fk_grade(p["dense"]), fk_grade(p["plain"])
    if fkp >= fkd:
        print(f"     note: plain version is not easier to read (FK {fkp:.1f} vs {fkd:.1f})")
    print(f"{p['id']:4} {str(same):14} {fkd:9.1f} {fkp:9.1f} "
          f"{mean_sentence_len(p['dense']):10.1f} {mean_sentence_len(p['plain']):10.1f}")
    if not same:
        print(f"     numbers differ: only in dense {sorted(nd - npl)}, only in plain {sorted(npl - nd)}")
    for r in p["roles"]:
        hits = [g for g in GIVEAWAY if g in r["describe"].lower()]
        if hits:
            ok = False
            print(f"     role '{r['role']}' description gives away layout: {hits}")

print("\nALL PAIRS OK" if ok else "\nFIX THE PROBLEMS ABOVE BEFORE RUNNING MODELS")
sys.exit(0 if ok else 1)
