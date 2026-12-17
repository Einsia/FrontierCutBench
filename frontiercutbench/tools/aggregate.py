"""Aggregate per-task score receipts into 9-family macro, L1/L2/L3, and 225-item leaderboards."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean
from typing import Any

FAMILIES = ("P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08", "P09")
EXPECTED_FAMILY_SIZES = {
    "P01": 30, "P02": 30, "P03": 30,
    "P04": 30, "P05": 30, "P06": 30,
    "P07": 15, "P08": 15, "P09": 15,
}


def aggregate_scores(scores_dir: Path, systems: list[str] | None = None) -> list[dict[str, Any]]:
    discovered: set[str] = set()
    by_sys_fam: dict[str, dict[str, list[float]]] = {}
    ok_counts: dict[str, int] = {}

    for fam in FAMILIES:
        fdir = scores_dir / fam
        if not fdir.is_dir():
            continue
        for tdir in sorted(fdir.iterdir()):
            if not tdir.is_dir():
                continue
            for jp in sorted(tdir.glob("*.json")):
                sk = jp.stem
                if systems and sk not in systems:
                    continue
                rec = json.loads(jp.read_text(encoding="utf-8"))
                sc = rec.get("score")
                if sc is None:
                    continue
                discovered.add(sk)
                by_sys_fam.setdefault(sk, {f: [] for f in FAMILIES})[fam].append(float(sc))
                if rec.get("status") == "scored":
                    ok_counts[sk] = ok_counts.get(sk, 0) + 1

    rows: list[dict[str, Any]] = []
    for sk in sorted(discovered):
        fam_avgs: dict[str, float] = {}
        all_vals: list[float] = []
        for fam in FAMILIES:
            vals = by_sys_fam[sk][fam]
            # Full-225 protocol: missing/failed tasks count as 0.0
            padded = vals + [0.0] * max(0, EXPECTED_FAMILY_SIZES[fam] - len(vals))
            fam_avgs[fam] = round(mean(padded), 2)
            all_vals.extend(padded)
        l1 = round(mean(fam_avgs[f] for f in ("P01", "P02", "P03")), 2)
        l2 = round(mean(fam_avgs[f] for f in ("P04", "P05", "P06")), 2)
        l3 = round(mean(fam_avgs[f] for f in ("P07", "P08", "P09")), 2)
        macro_9 = round(mean(fam_avgs[f] for f in FAMILIES), 2)
        w225 = round(mean(all_vals), 2)
        rows.append({
            "system": sk,
            **fam_avgs,
            "L1_avg": l1,
            "L2_avg": l2,
            "L3_avg": l3,
            "macro_9": macro_9,
            "weighted_225": w225,
            "delivered_ok_tasks": ok_counts.get(sk, 0),
        })

    rows.sort(key=lambda r: r["macro_9"], reverse=True)
    for idx, r in enumerate(rows, 1):
        r["rank"] = idx
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Aggregate FrontierCutBench score receipts.")
    ap.add_argument("--scores-dir", type=Path, required=True, help="Directory with <FAM>/<TASK_ID>/<system>.json")
    ap.add_argument("--out-csv", type=Path, default=None, help="Optional CSV output path")
    ap.add_argument("--out-json", type=Path, default=None, help="Optional JSON output path")
    ap.add_argument("--systems", nargs="*", default=None, help="Optional subset of systems")
    args = ap.parse_args(argv)

    rows = aggregate_scores(args.scores_dir, args.systems)
    fields = ["rank", "system", *FAMILIES, "L1_avg", "L2_avg", "L3_avg", "macro_9", "weighted_225", "delivered_ok_tasks"]
    if args.out_csv:
        args.out_csv.parent.mkdir(parents=True, exist_ok=True)
        with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"| Rank | System | L1 | L2 | L3 | Macro-9 | All-225 | Delivered |")
    print(f"|---:|---|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        print(f"| {r['rank']} | {r['system']} | {r['L1_avg']:.2f} | {r['L2_avg']:.2f} | {r['L3_avg']:.2f} | {r['macro_9']:.2f} | {r['weighted_225']:.2f} | {r['delivered_ok_tasks']}/225 |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
