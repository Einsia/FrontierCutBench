# FrontierCutBench Benchmark Results

This directory contains the machine-readable evaluation results for the 13 autonomous agent systems benchmarked across all **225 tasks** of FrontierCutBench (v1.0.0).

## Files

- `leaderboard_13x225.csv` / `leaderboard_13x225.json`: Per-family (`P01`–`P09`), per-tier (`L1_avg`, `L2_avg`, `L3_avg`), overall `macro_9`, and task-weighted `weighted_225` scores across all 13 evaluated systems.
- `pareto_summary_by_model.csv`: Token consumption, prompt-cache hit rate, wall-clock duration, and Token–Performance Pareto frontier flags for the 10 white-box CLI agents.

## Protocol & Telemetry Notes

1. **Full-225 Denominator (`scored_tasks = 225`):** Every system is evaluated over all 225 tasks. Explicit refusals, timeouts (`14,400 s`), runtime crashes, and missing or unparseable deliverables receive `0.00` and remain in the denominator (`delivered_ok_tasks` records how many tasks produced a valid deliverable).
2. **P09 Rubric Ceiling:** `P09` (Document-to-Video) enforces an explicit rubric ceiling of `70.0` (and `50.0` when zero target content windows are covered), reflecting the difficulty of open-ended document-to-video synthesis. See [`docs/en/scoring.md`](../docs/en/scoring.md).
3. **Token Telemetry Coverage (`pareto_summary_by_model.csv`):**
   - Commercial native applications (`Manus 2.0`, `ChatCut`, `CapCut EditPilot`) do not expose token usage (`token_coverage_tasks = 0`).
   - Among the 10 CLI agents, 8 have complete `225/225` token logs. **`Qwen4-Max`** has `token_coverage_tasks = 149/225` (76 tasks lacked usage logs due to CLI harness telemetry omissions) and **`Hunyuan-4`** has `token_coverage_tasks = 224/225` (1 missing task log). In `pareto_summary_by_model.csv`, `mean_*`, `median_*`, and `sum_total_tokens_all_tasks` are computed strictly over the `token_coverage_tasks` trajectories with recorded usage; per-task means remain directly comparable, whereas `sum_total_tokens_all_tasks` for `Qwen4-Max` reflects only the 149 logged tasks.
