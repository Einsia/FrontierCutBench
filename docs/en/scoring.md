# Scoring Methodology & Latest Rule Versions

All evaluators are frozen in `frontiercutbench/families/eval_p01.py` .. `eval_p09.py` (see `configs/evaluator_versions.json`). All VLM judging calls strip model/system identifiers and use `gemini-4-neon` (`thinkingLevel=MEDIUM`).

## Aggregation Protocol

- **Family score**: Arithmetic mean across all tasks in the family (30 for `P01`–`P06`, 15 for `P07`–`P09`). Timeouts, runtime failures, missing files, and explicit refusals receive `0.00` and remain in the full 225-task denominator.
- **Tier scores**: `L1 = mean(P01, P02, P03)`, `L2 = mean(P04, P05, P06)`, `L3 = mean(P07, P08, P09)`.
- **Primary metric**: `Macro-9 = mean(P01 .. P09)` (equal weight across all 9 families).

## Held-Out Verifier References & Official Evaluation

The complete scoring code for `P01`–`P09` is released in this repository for full methodological transparency and local extensibility. To prevent test-set contamination and benchmark hacking, verifier-side test ground-truth references (`evaluation_references/`, including L1 target intervals/mattes/clean frames, `P06` beat annotations, and L2/L3 task contracts) are **held out** from the public Hugging Face dataset archive:

- Container-side Harbor `tests/test.sh` checks **deliverable integrity only** (`result.mp4` decodability, plus `/out/submission/project/` presence for `P04`).
- Researchers may inspect every formula/prompt in `frontiercutbench/families/` and run any evaluator locally against custom reference fixtures via `--ref-dir`.
- For official evaluation on the held-out 225-task test references, please contact the maintainers via the project page (`https://lab.einsia.ai/frontiercutbench`) or GitHub Issues.

## Latest Frozen Evaluators

| Family | Level | Rule Version | Formula / Core Mechanism |
| --- | --- | --- | --- |
| **P01** | L1 | `p01-v1.0-mvp-aligned` | 4-stage deterministic AV alignment; `100 × mean(cov(e)^2) × focus^1.5 × audio` (`chronology` is logged for diagnostics only and does not enter the v1 score) |
| **P02** | L1 | `p02-mvp-exact-v1` | 8 fps verified matte evaluation; `100 × geom^2 × min(temporal, subject, bg, spot)` |
| **P03** | L1 | `p03-mvp-mixed-v1` | Per-fault error reduction with collateral-damage penalty & 12 kHz audio fidelity |
| **P04** | L2 | `p04-neon-mvp-perceptual-v4-8020` | Hard gate (editable project + non-copy + genuine-freeze >=2.0 s cap); 80% blinded VLM audit + 20% phase-tolerant (±0.40 s) programmatic harmonic coupling |
| **P05** | L2 | `p05-neon-v1` | Chapter coverage × weakest-chapter coverage × distortion ceiling (`40.0` if any distortion) × editing/duration factor |
| **P06** | L2 | `p06-neon-v2` | Hard music integrity gate (±0.25 s FFT cross-correlation) + dual-annotator MIR-calibrated beat GT + anti-gaming mechanical-cut/peak-chasing audit + multiplicative survival VLM verdict |
| **P07** | L3 | `p07-neon-v3` | Programmatic AV clock sync (≤120 ms) + speaker visibility + blinded directing rubric |
| **P08** | L3 | `p08-neon-v3` | Two-stage blind unfamiliar-viewer recall + source fidelity weakest-link coupling × delivery geometric mean |
| **P09** | L3 | `p09-neon-v1.4` | 5-window proportional coverage + core accuracy weakest-link + teaching/visual design + real-time readability factor; **explicit score ceiling `P09_CAP = 70.0`** (`P09_ZERO_WINDOW_CAP = 50.0` when zero key windows are covered) |

### Category-Specific Protocol Notes

- **P01 (`chronology` diagnostic):** While task instructions ask for highlights in source chronological order, v1 scoring focuses on event completeness, focus purity, and synchronized audio; `chronology` is computed and written to each receipt strictly as a diagnostic field without penalizing the v1 score.
- **P09 (Score Ceiling):** `eval_p09.py` enforces an explicit cap of `P09_CAP = 70.0` across all `P09` tasks (and `P09_ZERO_WINDOW_CAP = 50.0` if zero core paper/brief windows are covered, or `40.0`–`50.0` upon major directional/factual reversals). This ceiling is applied identically to every evaluated system.
