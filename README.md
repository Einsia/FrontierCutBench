# FrontierCutBench: Benchmarking AI Agents for Professional Video Editing and Creation

<p align="center">
  <a href="https://arxiv.org/abs/2612.29424"><img src="https://img.shields.io/badge/arXiv-2612.29424-B31B1B?style=flat-square" alt="arXiv:2612.29424" /></a>
  <a href="https://lab.einsia.ai/frontiercutbench/"><img src="https://img.shields.io/badge/Project%20Page-Website-315F85?style=flat-square" alt="Project Page" /></a>
  <a href="https://github.com/Einsia/FrontierCutBench"><img src="https://img.shields.io/badge/GitHub-Code-181717?style=flat-square&logo=github" alt="GitHub Code" /></a>
  <a href="https://huggingface.co/datasets/Einsia/FrontierCutBench"><img src="https://img.shields.io/badge/Hugging%20Face-Dataset-FFD21E?style=flat-square&logo=huggingface" alt="Hugging Face Dataset" /></a>
</p>

![FrontierCutBench overview: 225 end-to-end tasks across nine categories and three ground-truth determinacy tiers, paired with the overall leaderboard across 13 evaluated autonomous agents](docs/img/teaser.jpg)

Real-world video production requires an agent to close the entire editorial loop: comprehend raw multimodal footage, plan cuts, execute code or editing tools, and render a finished video. **FrontierCutBench** is an end-to-end benchmark of **225 real-world tasks** across **9 categories** spanning everyday post-production alongside frontier *Code2Video* and programmatic generation. Tasks are organized into three tiers of ground-truth determinacy: **Deterministic** tasks graded programmatically against exact targets (**L1**), **Reference-Guided** tasks combining reference checks with independent defect deduction (**L2**), and **Open-Ended** tasks evaluated through evidence-grounded rubrics calibrated to human judgment (**L3**).

## Benchmark Overview

FrontierCutBench contains **225 tasks** across **9 categories** and three ground-truth determinacy tiers (available in both English and Chinese Harbor 1.4 task editions on [Hugging Face](https://huggingface.co/datasets/Einsia/FrontierCutBench)):

| Tier | Determinacy & Evaluation | Category | Tasks | Typical Inputs |
| --- | --- | --- | ---: | --- |
| **L1** | *Deterministic* (100% programmatic vs. exact GT) | **P01** Event Extraction | 30 | 20–60 min sports/lecture/activity video |
| **L1** | *Deterministic* (100% programmatic vs. exact GT) | **P02** Human Matting | 30 | 30–150 s real-scene human motion video |
| **L1** | *Deterministic* (100% programmatic vs. exact GT) | **P03** Video Restoration | 30 | 5–12.5 min video with 6–10 reversible faults |
| **L2** | *Reference-Guided* (hard gates + reference checks + defect deduction) | **P04** Motion Replication | 30 | 12–80 s commercial/SaaS promo (`1080p@30fps`, zero pre-cut assets) |
| **L2** | *Reference-Guided* (hard gates + reference checks + defect deduction) | **P05** Interview Fine Cut | 30 | 30–45 min raw interview/podcast video |
| **L2** | *Reference-Guided* (hard gates + reference checks + defect deduction) | **P06** Music-Beat Editing | 30 | Full music track + multi-clip B-roll pool + dual-human beat GT |
| **L3** | *Open-Ended* (programmatic gates + evidence-grounded rubric) | **P07** Multi-Cam Directing | 15 | Asynchronous multi-camera feeds + master audio |
| **L3** | *Open-Ended* (programmatic gates + evidence-grounded rubric) | **P08** Long-Form Summary | 15 | 45–180 min documentary / narrative film (`90–600 s` target) |
| **L3** | *Open-Ended* (programmatic gates + evidence-grounded rubric) | **P09** Document-to-Video | 15 | Research paper PDF (7) or brand brief + vector assets (8) |
| **Total** | **9-Category Equal-Weight Macro Average** | **9 Categories** | **225** | **`P01-0001` – `P09-0015` (EN & ZH)** |

This repository contains the open-source evaluation suite (`P01`–`P09`), container base specification, task metadata index, leaderboard tables, and documentation. Bilingual task packages and source media are hosted on [Hugging Face](https://huggingface.co/datasets/Einsia/FrontierCutBench). To prevent test-set contamination, verifier-side ground-truth references (`evaluation_references/`) are held out from the public archive; see [`docs/en/scoring.md`](docs/en/scoring.md) for details. Model submissions, trajectories, and credentials are excluded.

## Leaderboard

Performance of 13 autonomous agents across all 225 FrontierCutBench tasks (0–100, higher is better), ranked by Overall 9-category macro-average. **Bold** and <u>underlined</u> entries mark the best and second-best scores per column. Coding models run at highest reasoning effort (`max`; `xhigh` for Gemini 4 Neon), except Claude Opus 5.5 at `high` effort to avoid thinking-time timeouts. Tasks with explicit refusal, timeout, or missing/invalid deliverables are scored 0 across the full 225-task denominator. Note that `P09` enforces an explicit rubric ceiling of `70.0` (`50.0` when zero key content windows are covered); see [`docs/en/scoring.md`](docs/en/scoring.md).

<table>
  <thead>
    <tr>
      <th rowspan="2" align="left">System</th>
      <th rowspan="2" align="left">Harness</th>
      <th rowspan="2" align="right">Overall</th>
      <th colspan="3" align="center">L1: Deterministic</th>
      <th colspan="3" align="center">L2: Ref-Guided</th>
      <th colspan="3" align="center">L3: Open-Ended</th>
    </tr>
    <tr>
      <th align="right">P01</th>
      <th align="right">P02</th>
      <th align="right">P03</th>
      <th align="right">P04</th>
      <th align="right">P05</th>
      <th align="right">P06</th>
      <th align="right">P07</th>
      <th align="right">P08</th>
      <th align="right">P09</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Manus 2.0</td>
      <td>Native App</td>
      <td align="right"><b>56.82</b></td>
      <td align="right"><b>37.51</b></td>
      <td align="right">47.04</td>
      <td align="right">61.58</td>
      <td align="right">86.49</td>
      <td align="right"><b>57.25</b></td>
      <td align="right"><b>52.05</b></td>
      <td align="right"><b>54.84</b></td>
      <td align="right"><b>52.18</b></td>
      <td align="right">62.41</td>
    </tr>
    <tr>
      <td>GPT-6.3-astra</td>
      <td>Codex</td>
      <td align="right"><u>56.79</u></td>
      <td align="right">33.95</td>
      <td align="right"><b>48.41</b></td>
      <td align="right"><b>73.47</b></td>
      <td align="right"><b>94.61</b></td>
      <td align="right">49.98</td>
      <td align="right">47.22</td>
      <td align="right">51.08</td>
      <td align="right"><u>49.02</u></td>
      <td align="right"><u>63.38</u></td>
    </tr>
    <tr>
      <td>Gemini 4 Neon</td>
      <td>Antigravity</td>
      <td align="right">55.87</td>
      <td align="right"><u>35.60</u></td>
      <td align="right"><u>47.41</u></td>
      <td align="right"><u>65.70</u></td>
      <td align="right"><u>86.79</u></td>
      <td align="right"><u>55.69</u></td>
      <td align="right">49.46</td>
      <td align="right"><u>51.74</u></td>
      <td align="right">47.62</td>
      <td align="right">62.82</td>
    </tr>
    <tr>
      <td>GPT-6.2-astra</td>
      <td>Codex</td>
      <td align="right">48.41</td>
      <td align="right">32.37</td>
      <td align="right">37.44</td>
      <td align="right">50.15</td>
      <td align="right">64.37</td>
      <td align="right">40.81</td>
      <td align="right"><u>51.09</u></td>
      <td align="right">49.69</td>
      <td align="right">48.06</td>
      <td align="right">61.68</td>
    </tr>
    <tr>
      <td>Claude Opus 5.5</td>
      <td>Claude Code</td>
      <td align="right">47.14</td>
      <td align="right">26.88</td>
      <td align="right">40.42</td>
      <td align="right">38.95</td>
      <td align="right">84.77</td>
      <td align="right">35.41</td>
      <td align="right">46.69</td>
      <td align="right">49.83</td>
      <td align="right">42.09</td>
      <td align="right">59.20</td>
    </tr>
    <tr>
      <td>GPT-6.2-sol</td>
      <td>Codex</td>
      <td align="right">46.92</td>
      <td align="right">33.16</td>
      <td align="right">38.25</td>
      <td align="right">35.99</td>
      <td align="right">66.19</td>
      <td align="right">37.91</td>
      <td align="right">49.80</td>
      <td align="right">50.22</td>
      <td align="right">46.91</td>
      <td align="right"><b>63.87</b></td>
    </tr>
    <tr>
      <td>GLM-5.4</td>
      <td>ZCode</td>
      <td align="right">40.49</td>
      <td align="right">16.05</td>
      <td align="right">42.81</td>
      <td align="right">25.06</td>
      <td align="right">74.01</td>
      <td align="right">28.62</td>
      <td align="right">41.39</td>
      <td align="right">47.42</td>
      <td align="right">34.73</td>
      <td align="right">54.28</td>
    </tr>
    <tr>
      <td>Kimi-K3.1-Pro</td>
      <td>Kimi CLI</td>
      <td align="right">40.45</td>
      <td align="right">24.01</td>
      <td align="right">38.53</td>
      <td align="right">23.81</td>
      <td align="right">76.23</td>
      <td align="right">25.39</td>
      <td align="right">36.67</td>
      <td align="right">50.68</td>
      <td align="right">31.04</td>
      <td align="right">57.69</td>
    </tr>
    <tr>
      <td>Qwen4-Max</td>
      <td>Qwen Code</td>
      <td align="right">39.57</td>
      <td align="right">20.33</td>
      <td align="right">37.15</td>
      <td align="right">22.77</td>
      <td align="right">73.97</td>
      <td align="right">27.34</td>
      <td align="right">41.51</td>
      <td align="right">44.33</td>
      <td align="right">31.73</td>
      <td align="right">56.96</td>
    </tr>
    <tr>
      <td>DeepSeek-v4.1-Flash</td>
      <td>ZCode</td>
      <td align="right">38.24</td>
      <td align="right">15.78</td>
      <td align="right">40.36</td>
      <td align="right">20.12</td>
      <td align="right">67.93</td>
      <td align="right">24.30</td>
      <td align="right">41.12</td>
      <td align="right">40.65</td>
      <td align="right">33.39</td>
      <td align="right">60.54</td>
    </tr>
    <tr>
      <td>Hunyuan-4</td>
      <td>CodeBuddy</td>
      <td align="right">32.69</td>
      <td align="right">12.67</td>
      <td align="right">25.91</td>
      <td align="right">17.10</td>
      <td align="right">71.36</td>
      <td align="right">21.34</td>
      <td align="right">35.05</td>
      <td align="right">39.44</td>
      <td align="right">27.48</td>
      <td align="right">43.85</td>
    </tr>
    <tr>
      <td>ChatCut</td>
      <td>Native App</td>
      <td align="right">32.48</td>
      <td align="right">13.98</td>
      <td align="right">17.68</td>
      <td align="right">18.99</td>
      <td align="right">60.94</td>
      <td align="right">23.24</td>
      <td align="right">45.26</td>
      <td align="right">40.52</td>
      <td align="right">20.13</td>
      <td align="right">51.58</td>
    </tr>
    <tr>
      <td>CapCut EditPilot</td>
      <td>Native App</td>
      <td align="right">4.03</td>
      <td align="right">3.25</td>
      <td align="right">0.00</td>
      <td align="right">0.81</td>
      <td align="right">0.00</td>
      <td align="right">2.64</td>
      <td align="right">0.00</td>
      <td align="right">12.83</td>
      <td align="right">16.78</td>
      <td align="right">0.00</td>
    </tr>
  </tbody>
</table>

Full machine-readable tables, Token–Performance Pareto metrics, and telemetry coverage notes are available in [`results/README.md`](results/README.md), [`results/leaderboard_13x225.csv`](results/leaderboard_13x225.csv), and [`results/pareto_summary_by_model.csv`](results/pareto_summary_by_model.csv).

## Quickstart

```bash
# 1. Install evaluator package
pip install -e .

# 2. Configure VLM judge credentials for L2/L3 (L1 runs offline with zero API calls)
cp .env.example .env

# 3. Download the English tasks (~53 GB; downloading both en/ and zh/ totals ~105 GB)
huggingface-cli download Einsia/FrontierCutBench --repo-type dataset \
  --include "README.md" "LICENSE" "dataset_manifest.json" "tasks/en/*" \
  --local-dir ./dataset

# 4. Verify dataset integrity
python -m frontiercutbench verify-dataset --dataset-dir ./dataset

# 5. Run a Harbor task (bundled tests/test.sh checks deliverable integrity only)
harbor run -p ./dataset/tasks/en/P04-0001 -a <agent> -m <model>

# 6. Aggregate per-task score receipts into leaderboard tables
python -m frontiercutbench aggregate --scores-dir ./runs/scores --out-csv ./runs/leaderboard.csv
```

## Documentation

- **[Installation and running](docs/installation.md)** — environment setup, Harbor execution, and evaluation CLI.
- **[Documentation index](docs/README.md)** · **[中文文档](docs/cn/README.md)** — task specifications, scoring formulas, and model settings.

## License

Benchmark code is licensed under [Apache-2.0](LICENSE). Individual video, audio, and document assets in the dataset retain their respective original licenses and attribution.
