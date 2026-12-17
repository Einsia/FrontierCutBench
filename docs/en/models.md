# Evaluated Systems & Experimental Settings

## CLI Agents (Harbor Linux Containers)

All 10 CLI agents run inside the identical Harbor Ubuntu 24.04 container (`4 vCPU`, `16 GB RAM`, `40 GB` disk, `4 h` timeout per task):
- **Codex**: `GPT-6.3-astra`, `GPT-6.2-astra`, `GPT-6.2-sol` (`max` reasoning effort)
- **Antigravity (`1.5.27`)**: `Gemini 4 Neon` (`xhigh` reasoning effort)
- **Claude Code (`2.1.346`, 1M context + 1h cache)**: `Claude Opus 5.5` (`high` reasoning effort)
- **ZCode**: `GLM-5.4`, `DeepSeek-v4.1-Flash` (`max` reasoning effort)
- **Kimi CLI**: `Kimi-K3.1-Pro` (`max` reasoning effort)
- **Qwen Code**: `Qwen4-Max` (`max` reasoning effort)
- **CodeBuddy**: `Hunyuan-4` (`max` reasoning effort)

## Commercial Native Apps

- **Manus 2.0**: cloud multimodal native app
- **ChatCut**: vertical AI video editing native desktop app
- **CapCut EditPilot**: mainstream NLE native app with built-in AI assistant

## Results & Token Telemetry Coverage

Full 13-system scores (`scored_tasks = 225` for every system under the full-225 denominator) and 10-model white-box Token–Performance Pareto data are provided in [`results/leaderboard_13x225.csv`](../../results/leaderboard_13x225.csv) and [`results/pareto_summary_by_model.csv`](../../results/pareto_summary_by_model.csv) (see [`results/README.md`](../../results/README.md)).

- **Token telemetry note:** Among the 10 CLI agents, 8 have complete `225/225` trajectory token logs; `Qwen4-Max` has `149/225` logged trajectories (76 tasks omitted token telemetry in harness logs) and `Hunyuan-4` has `224/225`. All per-task token statistics in `pareto_summary_by_model.csv` are computed over `token_coverage_tasks`; commercial native apps do not expose token telemetry (`0/225`).
