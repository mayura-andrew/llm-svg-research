# Pilot capability report

120 diagrams scored from 2 models; 0 excluded ({}), to be re-run, never scored.

Scores are automatic geometry checks (scripts/auto_check.py). 

## Correct rate by model, prompt and wording

| Model | Prompt | Wording | Correct | 95% CI | Renders | Tagged | Flipped |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Gemma 4 12B | zero_shot | dense | 1/15 (7%) | 1-30% | 80% | 100% | 2/9 |
| Gemma 4 12B | zero_shot | plain | 0/15 (0%) | 0-20% | 100% | 87% | 0/8 |
| Gemma 4 12B | planning_cot | dense | 10/15 (67%) | 42-85% | 93% | 87% | 0/8 |
| Gemma 4 12B | planning_cot | plain | 11/15 (73%) | 48-89% | 93% | 93% | 0/8 |
| Qwen3.5 9B | zero_shot | dense | 0/15 (0%) | 0-20% | 87% | 80% | 6/6 |
| Qwen3.5 9B | zero_shot | plain | 1/15 (7%) | 1-30% | 93% | 93% | 6/9 |
| Qwen3.5 9B | planning_cot | dense | 8/15 (53%) | 30-75% | 100% | 87% | 1/8 |
| Qwen3.5 9B | planning_cot | plain | 9/15 (60%) | 36-80% | 100% | 93% | 0/8 |

## Headline numbers

- Planning prompt: 38/60 correct (63%, 95% CI 51--74%); zero-shot: 2/60 (3%, 1--11%).
- Zero-shot orientation flips (P1, P2, P4): dense 8/15, plain 6/17; paired exact McNemar p = 0.12.
- Paired correctness, all prompts: correct only when dense 5, only when plain 7 (exact McNemar p = 0.77).
- Most common error among 80 failed diagrams: D1 proportions off (64).

## Error profile (failed diagrams; one diagram can carry several codes)

- D1 proportions off: 64
- D2 water outside: 23
- C1 flipped orientation: 15
- D4 invalid SVG: 8
- D3 labels missing: 8
- C3 object missing or untagged: 7
- C4 wrong relation: 7
- C2 wrong reference point: 2

This is a pilot: report rates, intervals and paired counts; do not claim significance.
