# Installation and Running

[Overview](../README.md) · [Documentation](README.md) · [中文文档](cn/README.md)

## 1. Prerequisites

- Linux x86-64 (recommended), Python 3.11+
- `ffmpeg` and `ffprobe` on `PATH` (libx264 + AAC enabled)
- Docker & Harbor CLI (`harbor`) for running containerized agent rollouts

## 2. Install the Codebase

```bash
git clone https://github.com/Einsia/FrontierCutBench.git
cd FrontierCutBench
pip install -e .
```

## 3. Download the Dataset

Each language split (`tasks/en/` or `tasks/zh/`) is **~53 GB** (downloading both splits totals **~105 GB**). Download only the language you need:

```bash
huggingface-cli download Einsia/FrontierCutBench --repo-type dataset \
  --include "README.md" "LICENSE" "dataset_manifest.json" "tasks/en/*" \
  --local-dir ./dataset
```

## 4. Configure Environment Variables

Copy `.env.example` to `.env`:
- `GEMINI_API_KEY`: API key for the multimodal VLM judge (`gemini-4-neon`, used for L2/L3 evaluation; L1 tasks `P01`–`P03` are 100% programmatic and run offline).
- `GEMINI_BASE_URL`: Gemini-compatible base URL (defaults to `https://generativelanguage.googleapis.com/v1beta`).
- `FRONTIERCUTBENCH_DATASET_DIR`: Path to the downloaded Harbor dataset (`./dataset`).
- `FRONTIERCUTBENCH_REF_DIR`: Path to verifier-side ground-truth references (`evaluation_references/`). Note that test ground-truth references are held out from the public Hugging Face archive to prevent contamination; point this variable to your own reference fixtures when testing custom tasks locally, or follow [`docs/en/scoring.md`](en/scoring.md) for official test evaluation.

## 5. Standard Harbor Container Environment

Every Harbor task builds on Ubuntu 24.04 (`docker/Dockerfile.task-base`) with:
- `ffmpeg`, `python3`, `numpy`, `opencv`, `scipy`, `pillow`, `cairo`, `nodejs`, `npm`, `git`, `jq`, DejaVu/Liberation/Noto/CJK fonts
- `skia-python`, `faster-whisper`, `av`, `cairosvg`
- Resources per task: `4 vCPU`, `16 GB RAM`, `40 GB` storage, `14,400 s` (4 h) agent timeout, read-only `/workspace/Input/`, deliverable at `/out/submission/result.mp4` (plus `/out/submission/project/` for `P04`).
- The bundled `tests/test.sh` inside each Harbor package verifies **deliverable integrity only** (file existence, non-empty size, valid `ffprobe`/`ffmpeg` decode, plus `/out/submission/project/` presence for `P04`). Quality scoring (0–100) is run separately via the evaluators in `frontiercutbench/families/`.

## 6. Verify Dataset & Run CLI Utilities

```bash
python -m frontiercutbench verify-dataset --dataset-dir "$FRONTIERCUTBENCH_DATASET_DIR"
python -m frontiercutbench versions
python -m frontiercutbench aggregate --scores-dir ./runs/scores --out-csv ./runs/leaderboard.csv
```
