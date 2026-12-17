"""Shared scoring primitives, receipt storage, and statistical summaries."""
from __future__ import annotations

from collections import defaultdict
from decimal import Decimal, ROUND_HALF_UP
import math
from pathlib import Path
from statistics import mean, pstdev
from typing import Any

from frontiercutbench.core.paths import REPORTS_DIR, SCORES_DIR, read_json, write_json

ANCHORS_6 = (0.0, 0.15, 0.35, 0.60, 0.80, 1.0)
ANCHORS_5 = (0.0, 0.20, 0.45, 0.70, 1.0)
PENALTY = {"minor": 2, "visible": 5, "major": 12, "misleading": 25, "systemic": 45}


def round2(value: float) -> float:
    if not math.isfinite(value):
        raise ValueError(f"Non-finite score: {value}")
    clamped = max(0.0, min(100.0, float(value)))
    return float(Decimal(str(clamped)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def clamp01(value: float) -> float:
    if not math.isfinite(value):
        raise ValueError(f"Non-finite ratio: {value}")
    return max(0.0, min(1.0, float(value)))


def duration_penalty(
    duration_s: float,
    lo_s: float,
    hi_s: float,
    step_s: float,
    pts_per_step: int = 2,
) -> int:
    over = max(0.0, lo_s - duration_s, duration_s - hi_s)
    if over <= 1e-6:
        return 0
    return pts_per_step * math.ceil(round(over, 3) / step_s)


def deduplicate_incidents(
    incidents: list[dict[str, Any]],
    duration_s: float,
    allowed_codes: set[str] | None = None,
) -> tuple[int, list[dict[str, Any]]]:
    """Validate and sum independent incident penalties without double counting."""
    total = 0
    seen: set[tuple[str, float, float]] = set()
    kept: list[dict[str, Any]] = []
    for inc in incidents or []:
        sev = str(inc.get("severity", "")).lower().strip()
        if sev not in PENALTY:
            continue
        code = str(inc.get("code") or inc.get("root_cause_id") or inc.get("cause") or "incident").strip()
        if allowed_codes is not None and code not in allowed_codes:
            continue
        start = max(0.0, float(inc.get("start", 0.0)))
        end = min(duration_s + 0.5, max(start, float(inc.get("end", start))))
        cause = str(inc.get("cause") or inc.get("observation") or "").strip()
        if not cause:
            continue
        root_id = str(inc.get("root_cause_id") or "").strip()
        key = (root_id or cause[:40], round(start, 1), round(end, 1))
        if root_id and any(k[0] == root_id for k in seen):
            continue
        if key in seen:
            continue
        seen.add(key)
        pts = PENALTY[sev]
        total += pts
        kept.append(
            {
                "code": code,
                "root_cause_id": root_id or f"rc_{len(kept)+1}",
                "severity": sev,
                "points": pts,
                "start": round(start, 2),
                "end": round(end, 2),
                "cause": cause,
                "impact": str(inc.get("impact") or "").strip(),
            }
        )
    return total, kept


def receipt_path(family: str, task_id: str, system: str) -> Path:
    return SCORES_DIR / family / task_id / f"{system}.json"


def save_receipt(family: str, task_id: str, system: str, receipt: dict[str, Any]) -> Path:
    return write_json(receipt_path(family, task_id, system), receipt)


def load_receipt(family: str, task_id: str, system: str) -> dict[str, Any] | None:
    p = receipt_path(family, task_id, system)
    if not p.is_file():
        return None
    return read_json(p)


def load_family_receipts(family: str) -> list[dict[str, Any]]:
    fdir = SCORES_DIR / family
    if not fdir.is_dir():
        return []
    out = []
    for p in sorted(fdir.glob("*/*.json")):
        try:
            out.append(read_json(p))
        except Exception:
            pass
    return out


def summarize_family(family: str, write_report: bool = True) -> dict[str, Any]:
    receipts = load_family_receipts(family)
    by_sys: dict[str, list[float]] = defaultdict(list)
    by_task: dict[str, list[float]] = defaultdict(list)
    errors = []
    zeros = 0
    scored = 0

    for r in receipts:
        st = r.get("status")
        if st in ("scored", "terminal_zero"):
            s = float(r["score"])
            by_sys[r["system"]].append(s)
            by_task[r["task_id"]].append(s)
            scored += 1
            if s == 0.0:
                zeros += 1
        elif st == "error":
            errors.append(r)

    sys_means = {
        sys_id: round2(mean(vals)) if vals else None
        for sys_id, vals in sorted(by_sys.items(), key=lambda kv: -(mean(kv[1]) if kv[1] else -1))
    }
    task_stds = [pstdev(vals) for vals in by_task.values() if len(vals) >= 2]
    all_scores = [s for vals in by_sys.values() for s in vals]

    summary = {
        "family": family,
        "scored_slots": scored,
        "error_slots": len(errors),
        "tasks_with_scores": len(by_task),
        "zero_rate": round(zeros / scored, 4) if scored else 0.0,
        "overall_mean": round2(mean(all_scores)) if all_scores else 0.0,
        "overall_std": round2(pstdev(all_scores)) if len(all_scores) >= 2 else 0.0,
        "mean_intra_task_std": round2(mean(task_stds)) if task_stds else 0.0,
        "min_intra_task_std": round2(min(task_stds)) if task_stds else 0.0,
        "max_intra_task_std": round2(max(task_stds)) if task_stds else 0.0,
        "system_means": sys_means,
        "system_counts": {k: len(v) for k, v in by_sys.items()},
    }

    if write_report:
        lines = [
            f"# {family} Evaluation Summary",
            "",
            f"- Scored slots: {scored} (errors: {len(errors)}, zero rate: {summary['zero_rate']:.1%})",
            f"- Mean intra-task SD: {summary['mean_intra_task_std']:.2f} (range {summary['min_intra_task_std']:.2f}–{summary['max_intra_task_std']:.2f})",
            "",
            "| System | Scored Tasks | Mean | Min | Max |",
            "|---|---:|---:|---:|---:|",
        ]
        for sys_id in sorted(by_sys, key=lambda k: -mean(by_sys[k])):
            vals = by_sys[sys_id]
            lines.append(
                f"| {sys_id} | {len(vals)} | {mean(vals):.2f} | {min(vals):.2f} | {max(vals):.2f} |"
            )
        lines.extend(["", "## Per-Task Statistics", "", "| Task ID | Samples | Min | Max | Std | Zeros |", "|---|---:|---:|---:|---:|---:|"])
        for tid in sorted(by_task):
            vals = by_task[tid]
            sd = pstdev(vals) if len(vals) >= 2 else 0.0
            zc = sum(1 for x in vals if x == 0.0)
            lines.append(f"| {tid} | {len(vals)} | {min(vals):.2f} | {max(vals):.2f} | {sd:.2f} | {zc} |")
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        (REPORTS_DIR / f"{family}_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    return summary
