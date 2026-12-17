"""Functional, hygiene, and config integrity tests for FrontierCutBench."""
from __future__ import annotations

import csv
import importlib
import json
from pathlib import Path
import re
from statistics import mean

REPO_ROOT = Path(__file__).resolve().parents[1]

GENERIC_SECRET_PATTERNS = [
    re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"\bAKIA[A-Z0-9]{12,}\b"),
    re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bgh[po]_[A-Za-z0-9]{20,}\b"),
]
LEGACY_NAME_RE = re.compile(r"\b(VideoCutBench|FinalCutBench|VCB_HARBOR)\b")
CJK_RE = re.compile(r"[\u4e00-\u9fff]")


def test_no_credentials_or_legacy_names() -> None:
    hits: list[str] = []
    for p in REPO_ROOT.rglob("*"):
        if not p.is_file() or ".git" in p.parts or "__pycache__" in p.parts or p.name == "test_smoke.py":
            continue
        if p.suffix in {".png", ".jpg", ".jpeg", ".pdf", ".mp4", ".pyc"}:
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        for pat in GENERIC_SECRET_PATTERNS:
            m = pat.search(txt)
            if m:
                hits.append(f"{p.relative_to(REPO_ROOT)}: secret pattern matched")
        m_leg = LEGACY_NAME_RE.search(txt)
        if m_leg:
            hits.append(f"{p.relative_to(REPO_ROOT)}: legacy name {m_leg.group(0)}")
    assert not hits, f"Hygiene violations: {hits}"


def test_python_code_is_english_only() -> None:
    hits: list[str] = []
    for p in (REPO_ROOT / "frontiercutbench").rglob("*.py"):
        txt = p.read_text(encoding="utf-8")
        if CJK_RE.search(txt):
            hits.append(str(p.relative_to(REPO_ROOT)))
    assert not hits, f"Unexpected CJK characters in Python modules: {hits}"


def test_evaluator_imports_and_versions() -> None:
    cfg = json.loads((REPO_ROOT / "configs/evaluator_versions.json").read_text(encoding="utf-8"))
    assert cfg["task_count"] == 225
    assert len(cfg["families"]) == 9
    for i in range(1, 10):
        fam = f"P0{i}"
        mod = importlib.import_module(f"frontiercutbench.families.eval_p0{i}")
        assert mod is not None
        assert getattr(mod, "RULE_VERSION") == cfg["families"][fam]["rule_version"]


def test_benchmark_tasks_index_clean() -> None:
    bt = json.loads((REPO_ROOT / "configs/benchmark_tasks.json").read_text(encoding="utf-8"))
    tasks = bt["tasks"]
    assert len(tasks) == 225
    for t in tasks:
        title = t.get("title_en") or t.get("title") or ""
        assert not title.endswith((".webm", ".mp4", ".mkv", ".mov")), f"Dirty title: {t['task_id']}: {title}"


def test_leaderboard_results_consistent() -> None:
    csv_rows = list(csv.DictReader((REPO_ROOT / "results/leaderboard_13x225.csv").open(encoding="utf-8")))
    json_rows = json.loads((REPO_ROOT / "results/leaderboard_13x225.json").read_text(encoding="utf-8"))
    pareto_rows = list(csv.DictReader((REPO_ROOT / "results/pareto_summary_by_model.csv").open(encoding="utf-8")))
    assert len(csv_rows) == len(json_rows) == len(pareto_rows) == 13
    for r_csv, r_json, r_par in zip(csv_rows, json_rows, pareto_rows):
        assert r_csv["system"] == r_json["system"] == r_par["system"]
        assert r_csv["display_name"] == r_json["display_name"] == r_par["display_name"]
        assert int(r_csv["scored_tasks"]) == 225
        assert int(r_json["scored_tasks"]) == 225
        fams = [float(r_csv[f"P0{i}"]) for i in range(1, 10)]
        assert abs(float(r_csv["macro_9"]) - mean(fams)) <= 0.02
        w_expected = (sum(fams[:6]) * 30 + sum(fams[6:]) * 15) / 225.0
        assert abs(float(r_csv["weighted_225"]) - w_expected) <= 0.03


def test_harbor_instruction_and_candidate_collection(tmp_path: Path, monkeypatch) -> None:
    from frontiercutbench.core import paths

    # Create a minimal Harbor 1.4 task package
    task_root = tmp_path / "dataset" / "tasks" / "en" / "P05-0001"
    env_dir = task_root / "environment"
    (env_dir / "Input").mkdir(parents=True)
    (task_root / "instruction.md").write_text("# P05-0001\nEdit the interview.\n", encoding="utf-8")

    # Create a minimal candidate delivery
    deliveries = tmp_path / "deliveries"
    cdir = deliveries / "sys_a" / "P05-0001"
    cdir.mkdir(parents=True)
    (cdir / "result.mp4").write_bytes(b"fake-mp4-bytes")

    monkeypatch.setattr(paths, "DATASET_ROOT", tmp_path / "dataset")
    monkeypatch.setattr(paths, "SUBMISSIONS_DIR", deliveries)

    inst = paths.load_task_instruction("P05-0001", env_dir)
    assert "Edit the interview." in inst

    cands = paths.collect_family_candidates("P05", task_ids=["P05-0001"], systems=["sys_a"])
    assert len(cands) == 1
    assert "manifest_sha256" in cands[0]
    assert "job_dir" in cands[0]
    assert cands[0]["status"] == "ready"


def test_aggregate_full_225_padding(tmp_path: Path) -> None:
    from frontiercutbench.tools.aggregate import aggregate_scores

    p = tmp_path / "P01" / "P01-0001"
    p.mkdir(parents=True)
    (p / "demo_sys.json").write_text(json.dumps({"score": 90.0, "status": "scored"}), encoding="utf-8")
    rows = aggregate_scores(tmp_path)
    assert len(rows) == 1
    assert rows[0]["P01"] == 3.0  # 90.0 / 30 tasks
    assert rows[0]["delivered_ok_tasks"] == 1


def test_p09_scoring_caps_and_english_reversal() -> None:
    from frontiercutbench.families import eval_p09

    assert eval_p09.P09_CAP == 70.0
    assert eval_p09.P09_ZERO_WINDOW_CAP == 50.0
    assert eval_p09.KNOWN_SOURCE_PAGES == {
        "P09-0003": (24, 41, 42),
        "P09-0006": (20, 21, 22, 23),
    }

    contract = {
        "rubric_profile": "research",
        "duration_range_s": [60.0, 120.0],
        "rubric": {
            "dimensions": {
                "method": {"weight": 0.35},
                "evidence": {"weight": 0.35},
                "teaching": {"weight": 0.2},
                "reading": {"weight": 0.1},
            }
        },
    }
    windows = [[5.0, 15.0], [20.0, 30.0], [40.0, 50.0], [60.0, 70.0], [75.0, 85.0]]
    clean_wins = [{"marks": [2, 2, 2]} for _ in range(5)]

    review_clean = {
        "dimensions": {
            "method": {"level": 5, "reason": "accurate", "defects": []},
            "evidence": {"level": 5, "reason": "accurate", "defects": []},
            "teaching": {"level": 5, "reason": "clear", "defects": []},
            "reading": {"level": 5, "reason": "comfortable", "defects": []},
        },
        "paper_checks": [
            {"axis": "method", "verdict": "supported", "pdf_page": 1, "direction_reversed": False, "impact": "none"},
            {"axis": "evidence", "verdict": "supported", "pdf_page": 2, "direction_reversed": False, "impact": "none"},
            {"axis": "teaching", "verdict": "supported", "pdf_page": 3, "direction_reversed": False, "impact": "none"},
        ],
        "windows": clean_wins,
        "gate": {"failed": False, "reason": ""},
        "reading_load": "comfortable",
        "incidents": [],
    }
    res = eval_p09.score_p09_review(review_clean, contract=contract, duration_s=90.0, windows=windows)
    assert res["score"] == 70.0

    # Zero-window cap -> 50.0
    review_zero = {**review_clean, "windows": [{"marks": [0, 0, 0]}] + clean_wins[1:]}
    res_zero = eval_p09.score_p09_review(review_zero, contract=contract, duration_s=90.0, windows=windows)
    assert res_zero["score"] <= 50.0

    # Direction reversal caps evidence dimension from 5 -> 3
    review_rev = {
        **review_clean,
        "paper_checks": [
            {"axis": "method", "verdict": "supported", "pdf_page": 1, "direction_reversed": False, "impact": "none"},
            {"axis": "evidence", "verdict": "contradiction", "pdf_page": 2, "direction_reversed": True, "impact": "reversed finding"},
            {"axis": "teaching", "verdict": "supported", "pdf_page": 3, "direction_reversed": False, "impact": "none"},
        ],
    }
    res_rev = eval_p09.score_p09_review(review_rev, contract=contract, duration_s=90.0, windows=windows)
    assert res_rev["factors"]["dimension_levels_final"]["evidence"] <= 3
