# Task Families & Bilingual Harbor Dataset

FrontierCutBench includes **225 tasks** across **9 video post-production families**, provided in both **English (`tasks/en/`)** and **Chinese (`tasks/zh/`)** Harbor 1.4 formats (~53 GB per language split on [Hugging Face](https://huggingface.co/datasets/Einsia/FrontierCutBench)).

## Bilingual Harbor Layout

```text
FrontierCutBench-dataset/
├── README.md
├── LICENSE
├── dataset_manifest.json
└── tasks/
    ├── en/<P01-0001 .. P09-0015>/
    │   ├── task.toml
    │   ├── instruction.md
    │   ├── environment/
    │   │   ├── Dockerfile
    │   │   ├── docker-compose.yaml
    │   │   └── Input/
    │   └── tests/test.sh
    └── zh/<P01-0001 .. P09-0015>/
        └── ...
```

> **Note:** `tests/test.sh` verifies deliverable integrity only (`result.mp4` decodability, plus `/out/submission/project/` presence for `P04`). Verifier-side ground-truth references (`evaluation_references/`) are held out from the public dataset archive to prevent test-set contamination.

## Family Summary

- **L1 (90 tasks — Deterministic, 100% Programmatic)**:
  - **P01 (30)**: Long-form event extraction (20–60 min sports/lecture/activity footage -> highlight reel preserving setup, action, outcome, and synced audio).
  - **P02 (30)**: Dynamic human matting (replace complex real-world backgrounds with pure chroma green `#00FF00` while preserving fine hair/clothing boundaries and temporal stability).
  - **P03 (30)**: Mixed-fault video restoration (detect and repair 6–10 localized reversible color, geometric, orientation, reversal, and frame-hold faults without damaging healthy regions or audio).
- **L2 (90 tasks — Reference-Guided, Programmatic + VLM Audit)**:
  - **P04 (30)**: Commercial motion graphics replication (re-create 12–80 s commercial/SaaS promos from scratch with editable project source under `/out/submission/project/`; zero pre-cut assets provided).
  - **P05 (30)**: Structured interview fine cut (condense 30–45 min raw interviews into chaptered highlights with zero meaning distortion; 14/30 English-prompted tasks feature original Chinese-language interview audio, and 5 long interviews yield two non-overlapping editorial segments with distinct thematic briefs).
  - **P06 (30)**: Beat-synced music montage (preserve full music track within ±0.25 s and align cuts/motion to musical phrases and accents calibrated against dual-annotator MIR-refined beat cues).
- **L3 (45 tasks — Open-Ended Creation, Programmatic Sync/Gates + Blinded VLM Rubric)**:
  - **P07 (15)**: Multi-camera live directing (sub-120 ms multi-camera audio-visual alignment and motivated camera switching).
  - **P08 (15)**: Long-form narrative summary (distill 45–180 min documentaries/films into coherent self-contained `90–600 s` summaries).
  - **P09 (15)**: Document-to-Video creation (7 academic paper explainers from `paper.pdf` + 8 brand/service promo videos from `brief.md` + vector assets).
