"""Unified CLI entry point for FrontierCutBench."""
from __future__ import annotations

import argparse
import importlib
import json
import os
from pathlib import Path
import sys

from frontiercutbench.tools.aggregate import main as aggregate_main
from frontiercutbench.tools.verify_dataset import main as verify_main

FAMILY_EVALUATORS = {
    "P01": "frontiercutbench.families.eval_p01",
    "P02": "frontiercutbench.families.eval_p02",
    "P03": "frontiercutbench.families.eval_p03",
    "P04": "frontiercutbench.families.eval_p04",
    "P05": "frontiercutbench.families.eval_p05",
    "P06": "frontiercutbench.families.eval_p06",
    "P07": "frontiercutbench.families.eval_p07",
    "P08": "frontiercutbench.families.eval_p08",
    "P09": "frontiercutbench.families.eval_p09",
}


def cmd_versions() -> int:
    cfg = Path(__file__).resolve().parents[1] / "configs/evaluator_versions.json"
    print(cfg.read_text(encoding="utf-8"))
    return 0


def cmd_evaluate(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="frontiercutbench evaluate", description="Run a FrontierCutBench family evaluator.")
    ap.add_argument("--family", required=True, choices=sorted(FAMILY_EVALUATORS), help="Task family (P01-P09)")
    ap.add_argument("--dataset-dir", type=Path, default=None, help="Path to FrontierCutBench dataset directory")
    ap.add_argument("--ref-dir", type=Path, default=None, help="Path to evaluation reference directory")
    ap.add_argument("--work-dir", type=Path, default=None, help="Working directory for caches and score receipts")
    args, extra = ap.parse_known_args(argv)

    if args.dataset_dir:
        os.environ["FRONTIERCUTBENCH_DATASET_DIR"] = str(args.dataset_dir.resolve())
    if args.ref_dir:
        os.environ["FRONTIERCUTBENCH_REF_DIR"] = str(args.ref_dir.resolve())
    if args.work_dir:
        os.environ["FRONTIERCUTBENCH_WORK_DIR"] = str(args.work_dir.resolve())

    mod = importlib.import_module(FAMILY_EVALUATORS[args.family])
    if hasattr(mod, "main"):
        sys.argv = [FAMILY_EVALUATORS[args.family]] + extra
        mod.main()
        return 0
    print(f"Evaluator module {FAMILY_EVALUATORS[args.family]} loaded cleanly (no CLI main).", file=sys.stderr)
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(
            "FrontierCutBench CLI\n\n"
            "Subcommands:\n"
            "  verify-dataset   Verify bilingual EN/ZH Harbor dataset integrity\n"
            "  evaluate         Run a task-family evaluator (P01-P09)\n"
            "  aggregate        Aggregate per-task receipts into leaderboard tables\n"
            "  versions         Print frozen latest evaluator rule versions\n"
        )
        return 0
    sub, rest = argv[0], argv[1:]
    if sub == "verify-dataset":
        return verify_main(rest)
    if sub == "aggregate":
        return aggregate_main(rest)
    if sub == "evaluate":
        return cmd_evaluate(rest)
    if sub == "versions":
        return cmd_versions()
    print(f"Unknown subcommand: {sub}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
