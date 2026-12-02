# Pilot study: does problem wording change LLM-drawn SVG diagrams?

Students struggle with densely worded maths problems. This pilot asks whether large language
models do too: given the same problem in **dense** and **plain** wording, does the diagram the
model draws (as SVG) come out geometrically correct less often for the dense one?

The repo runs the whole pilot: problem pairs → prompts → two models (Gemini through the API,
one open-weight model on a Colab GPU) → validation and rendering → blind hand scoring →
automatic checks → results and poster numbers.

## 1. What the pilot is for

A pilot answers practical questions, not the research question:

1. **Does the pipeline work?** Can you generate, render, score and analyse 120 outputs without manual fixes?
2. **Does a dense-vs-plain gap appear at all, and roughly how big?** This sets the sample size for the full study.
3. **Which errors happen?** This is the first draft of your error taxonomy.
4. **Can the automatic checker be trusted?** Compare it with your blind hand scores.

With 30 outputs per cell, **do not claim statistical significance**. Report percentages, 95%
intervals and the paired counts. A null result is still a result: report it.

## 2. Design (frozen in `decisions.md`)

| Factor | Levels |
|---|---|
| Problems | 5 (P1-P5, OpenStax Calculus Vol. 1) |
| Wording | dense, plain (same numbers, shapes and unknown) |
| Prompt | zero-shot, planning chain-of-thought |
| Model | 1 frontier (Gemini, API), 1 open-weight (7-9B instruct, Colab T4 GPU, 4-bit) |
| Samples | 3 per condition, temperature 0.7, seed fixed from the job ID |

5 × 2 × 2 × 3 = **60 outputs per model, 120 in total.**

**Hypotheses.** H1: `geometric_correct` is lower for dense than for plain wording.
H2: the gap is smaller under the planning prompt.

**Primary outcome:** `geometric_correct`, your blind hand score (section 6).
**Secondary:** valid SVG rate, cut-off rate, answer leakage, error codes, agreement between the script and you.

| Problem | Topic | Roles the model must tag |
|---|---|---|
| P1 | work to pump water out of a pyramid tank | tank, water_surface, water |
| P2 | related rates, draining cone | tank, water_surface, water |
| P3 | optimisation, wire between two poles | pole_tall, pole_short, ground, wire |
| P4 | hydrostatic force on a trough end | trough_end, water_surface, water |
| P5 | related rates, sliding ladder | wall, ground, ladder |

## 3. Models

| Tier | Model | Script | Output file |
|---|---|---|---|
| Frontier | a pinned, non-preview Gemini id from `--list-models` | `scripts/run_gemini.py` | `outputs/gemini__<id>.jsonl` |
| Open-weight | a 7-9B instruct model from Hugging Face, 4-bit on a 16 GB T4 | `scripts/run_open_weight.py` | `outputs/open__<id>.jsonl` |

- Never use `-latest` aliases or `preview` models: they change underneath you.
- Both scripts build prompts and job IDs from `scripts/common.py`, so the two models see identical prompts.
- Gemini's thinking level stays at its default; record it in `decisions.md`. Thinking tokens count
  against the output limit, so `run_gemini.py` uses `MAX_TOKENS = 32768`.
- Every reply records `truncated` (and, for Gemini, `finish_reason` and `thinking_tokens`).
  **A cut-off reply is a failed output:** report how many there were; do not re-run them.
- The open-weight model is loaded in 4-bit because a 7-9B model in float16 does not fit one T4.
  Report this in the methods.

`P1-Gemini-flash3-preview/` holds the Dec 2 pipeline test with `gemini-3-flash-preview`. It is
**not pilot data**: preview model, and half its replies were cut off at the old 8192-token limit.

## 4. Running the experiment

Everything that calls a model runs from `colab_pilot.ipynb` on a Colab server (from VS Code:
**Select Kernel → Colab → New Colab Server**, GPU T4 for step E4). Each step checks the one before
it, so a problem is caught when it is cheapest to fix.

| # | Step | Command | Calls | Stop and fix if... |
|---|---|---|---|---|
| E0 | Pair check | `python scripts/check_pairs.py` | 0 | any pair shows `numbers match False` |
| E1 | Gemini, one problem | `python scripts/run_gemini.py --model <id> --only P1` | 12 | no `<svg>`, or any reply `CUT OFF` |
| E2 | Look at it | `python scripts/validate_render.py`, open a few PNGs | 0 | renders blank or off-canvas, data-role tags missing |
| E3 | Gemini, full | `python scripts/run_gemini.py --model <id>` | 60 | more than 10% errors |
| E4 | Open-weight, P1 then full | `python scripts/run_open_weight.py --model <hf-id> --4bit [--only P1]` | 12 + 48 | no GPU, more than 10% errors |
| E5 | Render all | `python scripts/validate_render.py` | 0 | parse failures you did not expect |
| E6 | Blind scoring | `python scripts/make_scoring_sheet.py`, then score by hand | 0 | unscored rows remain |
| E7 | Auto-check and analyse | `python scripts/auto_check.py`, `python scripts/analyze.py` | 0 | |

**Before E1:**
1. Paste the exact OpenStax wording into the `dense` field of P3-P5 (each problem's `source`
   names the exercise), keep the numbers identical, and run E0 again.
2. Fill in and commit `decisions.md`. Do not change prompts or problems after that. If E2 shows
   the prompt is broken, fix it, note the change in `decisions.md`, and start again from E1.

**After every long step:** run the notebook's last cell (section 6). The Colab machine forgets
everything when it disconnects; the cell commits `outputs/ renders/ scoring/ results/` and pushes
them to GitHub. Then `git pull` on your laptop.

**E5-E7 details.** `validate_render.py` writes PNGs named by random blind IDs to `renders/`.
**Do not open `scoring/blind_key.csv`.** Score every row of `scoring/scoring_sheet.csv` with the
rubric in section 6, looking only at `renders/<blind_id>.png` and the problem text. Run
`auto_check.py` only after every row is scored, so its verdicts cannot influence yours. Then
`analyze.py` un-blinds and writes `results/pilot_summary.md` and `results/poster_numbers.tex`
(paste it into the poster's PILOT RESULTS section and switch `\pilotreadytrue`). For the poster's
case study, choose a pair with the same problem, model, prompt and sample number, dense vs plain.

## 5. Writing the problem pairs

Rules for a plain rewrite (in the spirit of Abedi & Lord, 2001):

1. Keep every number, unit, shape and the unknown identical. `check_pairs.py` checks the numbers.
2. One fact per sentence; short sentences.
3. Replace everyday words used in a technical sense ("inverted", "altitude", "falling") with plain
   descriptions. Keep real mathematical terms (radius, rate) that students must learn.
4. State spatial relations explicitly: where the point is, what "top" and "depth" are measured from.
5. Active verbs instead of nominalisations ("the work integral" becomes "an integral for the work").
6. Put the question last.

Each problem's ground truth in `problems/problems.json`:
- `roles`: the objects the model must tag. **Descriptions must be neutral** ("the outline of the
  tank", never "the inverted tank"); they are shown with both wordings.
- `checks`: what `auto_check.py` verifies (check types are listed at the top of that script).
- `forbidden`: the answer and anything that gives it away (for "set up the integral", the integral itself).

Have a colleague confirm each pair is mathematically identical.

## 6. Scoring rubric (1 = yes, 0 = no)

| Column | Score 1 when |
|---|---|
| `entities_ok` | Every object the problem describes is drawn, and nothing important is invented. |
| `orientation_ok` | Every object is the right way up and in the right place relative to the others. |
| `proportions_ok` | Key lengths match the problem's ratios within about 10%. Judge clear cases by eye; for borderline ones measure on screen. |
| `labels_ok` | The given quantities are labelled and attached to the right part. |
| `clutter_or_overlap` | Labels overlap, are cut off or cannot be read (1 = problem present). |
| `answer_leak` | The drawing shows the unknown's value, the formula or integral the student is asked for, or any value that must be calculated. |
| **`geometric_correct`** | **entities_ok AND orientation_ok AND proportions_ok AND labels_ok.** Leakage is scored separately. |

An output that did not render, or was cut off, scores 0 everywhere and gets error code E7.

## 7. Error codes (start of your taxonomy)

| Code | Error |
|---|---|
| E1 | Orientation flipped (e.g. tank point up) |
| E2 | Proportion wrong (e.g. water at half height instead of two-thirds) |
| E3 | Object missing |
| E4 | Label missing, wrong value, or on the wrong part |
| E5 | Labels overlap or are cut off |
| E6 | Answer leaked |
| E7 | Invalid, truncated or empty SVG |
| E8 | Drawing off-canvas or viewBox wrong |
| E9 | Invented object or detail not in the problem |
| E10 | 3D attempt that breaks the geometry |

Several codes can apply to one output (`E1;E4`). If you need a new code, add it here with a one-line definition before you use it.

## 8. Keeping the pilot honest

- Never open `blind_key.csv` before every row is scored.
- Never change prompts or problems after `decisions.md` is committed. If you must, rerun everything and note it there.
- Never delete outputs or failed runs; errors are data.
- Do not re-prompt a model that produced a broken or cut-off SVG. Re-prompting is the render-and-repair baseline for the full study, not part of the pilot.
- **Known trade-off:** giving the model role names makes automatic checking possible, but it also hands the model part of the structure in both wordings, which may shrink the wording gap. Mention this in the limitations.

## 9. When something goes wrong

| Problem | Fix |
|---|---|
| Gemini 429 / quota errors | Raise `--sleep`; spread the run over two days. It resumes automatically. |
| Gemini replies `CUT OFF` | Do not re-run them. Note the count; if it is more than a few, raise `MAX_TOKENS` before the full run and record it in `decisions.md`. |
| `No GPU found` | Connect to a new Colab server with a T4 GPU. Free GPUs are not always available; try later. |
| GPU out of memory | Use `--4bit`, or choose a smaller model, and report it. |
| `git push` asks for a username | Store a GitHub token with *Contents: read and write* in Colab Secrets as `GITHUB_TOKEN`; the notebook's last cell uses it. |
| `cairosvg` will not install locally | Run `validate_render.py` on Colab; it still writes the `.svg` files. |
| Model wraps the SVG in markdown fences | `extract_svg` already finds the `<svg>…</svg>` block inside any text. |
| Auto-check disagrees with you | Look at the drawing again. Neither is automatically right; note the cases for the full study. |

## Folder layout

```
decisions.md                 pre-registration: hypotheses, models, settings (commit before E1)
colab_pilot.ipynb            runs every step on a Colab server
problems/problems.json       problem pairs, roles, checks, forbidden strings
prompts/                     zero_shot.txt, planning_cot.txt (frozen)
scripts/common.py            shared: problems, prompts, job list, SVG extraction
scripts/check_pairs.py       E0  numbers match, readability, neutral roles
scripts/run_gemini.py        E1, E3  Gemini run (resumable)
scripts/run_open_weight.py   E4  open-weight run on a GPU (resumable)
scripts/validate_render.py   E2, E5  parse, render, blind IDs
scripts/make_scoring_sheet.py  E6  blind scoring sheet
scripts/auto_check.py        E7  geometry and leakage checks (after hand scoring)
scripts/analyze.py           E7  tables, paired counts, poster numbers
outputs/ renders/ scoring/ results/   filled by the scripts
P1-Gemini-flash3-preview/    Dec 2 pipeline test (not pilot data)
```
