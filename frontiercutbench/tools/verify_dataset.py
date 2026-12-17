"""Verify FrontierCutBench Harbor dataset completeness, permissions, and language hygiene."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import sys

CJK_RE = re.compile(r"[\u4e00-\u9fff]")
EXPECTED_COUNTS = {
    "P01": 30, "P02": 30, "P03": 30,
    "P04": 30, "P05": 30, "P06": 30,
    "P07": 15, "P08": 15, "P09": 15,
}
REQUIRED_FILES = [
    "task.toml",
    "instruction.md",
    "environment/Dockerfile",
    "environment/docker-compose.yaml",
    "tests/test.sh",
]


def verify_dataset(dataset_root: Path, languages: tuple[str, ...] | None = None) -> int:
    errors: list[str] = []
    manifest_p = dataset_root / "dataset_manifest.json"
    if not manifest_p.is_file():
        errors.append(f"Missing {manifest_p}")

    if languages is None:
        detected = tuple(
            lang for lang in ("en", "zh") if (dataset_root / "tasks" / lang).is_dir()
        )
        langs = detected if detected else ("en", "zh")
    else:
        langs = languages

    for lang in langs:
        lang_dir = dataset_root / "tasks" / lang
        if not lang_dir.is_dir():
            errors.append(f"Missing language directory: {lang_dir}")
            continue
        tids = sorted(d.name for d in lang_dir.iterdir() if d.is_dir() and d.name.startswith("P0"))
        if len(tids) != 225:
            errors.append(f"[{lang}] Expected 225 tasks, found {len(tids)}")
        by_fam: dict[str, int] = {}
        for tid in tids:
            by_fam[tid[:3]] = by_fam.get(tid[:3], 0) + 1
            tdir = lang_dir / tid
            for rel in REQUIRED_FILES:
                fp = tdir / rel
                if not fp.is_file():
                    errors.append(f"[{lang}/{tid}] Missing {rel}")
            test_sh = tdir / "tests/test.sh"
            if test_sh.is_file() and not os.access(test_sh, os.X_OK):
                errors.append(f"[{lang}/{tid}] tests/test.sh is not executable (chmod +x required)")
            inp_dir = tdir / "environment/Input"
            if not inp_dir.is_dir() or not any(inp_dir.iterdir()):
                errors.append(f"[{lang}/{tid}] Missing or empty environment/Input/")
            if lang == "en":
                inst_p = tdir / "instruction.md"
                if inst_p.is_file() and CJK_RE.search(inst_p.read_text(encoding="utf-8")):
                    errors.append(f"[en/{tid}] Stray CJK characters in instruction.md")
                brief = inp_dir / "brief.md"
                if brief.is_file() and CJK_RE.search(brief.read_text(encoding="utf-8")):
                    errors.append(f"[en/{tid}] Stray CJK characters in Input/brief.md")
                if inp_dir.is_dir():
                    for svg in sorted(inp_dir.rglob("*.svg")):
                        if CJK_RE.search(svg.read_text(encoding="utf-8", errors="ignore")):
                            rel_svg = svg.relative_to(tdir)
                            errors.append(f"[en/{tid}] Stray CJK characters in {rel_svg}")
        for fam, exp in EXPECTED_COUNTS.items():
            if by_fam.get(fam, 0) != exp:
                errors.append(f"[{lang}] Family {fam}: expected {exp}, got {by_fam.get(fam, 0)}")
            expected_ids = [f"{fam}-{i:04d}" for i in range(1, exp + 1)]
            actual_ids = sorted(t for t in tids if t.startswith(f"{fam}-"))
            if actual_ids != expected_ids:
                errors.append(f"[{lang}] Family {fam} IDs not contiguous 0001..{exp:04d}")

    if errors:
        print(f"Dataset verification FAILED with {len(errors)} error(s):", file=sys.stderr)
        for e in errors[:30]:
            print("  -", e, file=sys.stderr)
        return 1

    lang_summary = " + ".join(f"225 {lang.upper()}" for lang in langs)
    print(f"Dataset verification PASSED: {lang_summary} Harbor tasks valid at {dataset_root}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Verify FrontierCutBench Harbor dataset.")
    ap.add_argument("--dataset-dir", type=Path, required=True, help="Path to FrontierCutBench dataset root")
    ap.add_argument(
        "--lang",
        choices=("all", "en", "zh"),
        default="all",
        help="Language split to verify (default: auto-detect present splits, or both en+zh)",
    )
    args = ap.parse_args(argv)
    langs = None if args.lang == "all" else (args.lang,)
    return verify_dataset(args.dataset_dir, languages=langs)


if __name__ == "__main__":
    raise SystemExit(main())
