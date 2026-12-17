"""Dataset, reference, and working-directory path resolution for FrontierCutBench."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DATASET_ROOT = Path(os.environ.get("FRONTIERCUTBENCH_DATASET_DIR", str(REPO_ROOT / "dataset")))
REF_ROOT = Path(os.environ.get("FRONTIERCUTBENCH_REF_DIR", str(DATASET_ROOT / "evaluation_references")))
WORK_ROOT = Path(os.environ.get("FRONTIERCUTBENCH_WORK_DIR", str(REPO_ROOT / "runs")))

# Compatibility aliases used across P01-P09 evaluators
EVAL_ROOT = REPO_ROOT
PROJECT_ROOT = DATASET_ROOT
CONTRACTS_DIR = REF_ROOT / "contracts"
REF_V1_DIR = REF_ROOT / "references"
REF_BASE_DIR = REF_ROOT / "references"
MVP_RELEASE_DIR = REF_ROOT / "mvp_reference"
SUBMISSIONS_DIR = Path(os.environ.get("FRONTIERCUTBENCH_SUBMISSIONS_DIR", str(WORK_ROOT / "submissions")))
CACHE_DIR = WORK_ROOT / "cache"
SCORES_DIR = WORK_ROOT / "scores"
REPORTS_DIR = WORK_ROOT / "reports"

ACTIVE_FAMILIES = ("P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08", "P09")
ALL_SYSTEMS: tuple[str, ...] = ()
LEVEL_MAP = {
    "P01": "L1", "P02": "L1", "P03": "L1",
    "P04": "L2", "P05": "L2", "P06": "L2",
    "P07": "L3", "P08": "L3", "P09": "L3",
}


def resolve_path(raw: str | Path) -> Path:
    p = Path(str(raw))
    if p.is_absolute():
        return p
    if (DATASET_ROOT / p).exists():
        return DATASET_ROOT / p
    return REF_ROOT / p


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: str | Path, data: Any) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(p)
    return p


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def load_manifest() -> dict[str, dict[str, Any]]:
    mf = DATASET_ROOT / "dataset_manifest.json"
    if mf.is_file():
        data = read_json(mf)
        tasks = data.get("tasks", data)
        if isinstance(tasks, list):
            return {row["task_id"]: row for row in tasks}
        if isinstance(tasks, dict):
            return tasks
    cfg = REPO_ROOT / "configs/benchmark_tasks.json"
    if cfg.is_file():
        data = read_json(cfg)
        tasks = data.get("tasks", data)
        if isinstance(tasks, list):
            return {row["task_id"]: row for row in tasks}
        if isinstance(tasks, dict):
            return tasks
    return {}


def get_family_tasks(family: str) -> list[str]:
    mf = load_manifest()
    return sorted(tid for tid, info in mf.items() if info.get("family") == family or tid.startswith(f"{family}-"))


def get_task_packet_dir(task_id: str, lang: str = "en") -> Path:
    override = os.environ.get("FRONTIERCUTBENCH_TASK_DIR", "").strip()
    if override:
        return Path(override)
    cand = DATASET_ROOT / "tasks" / lang / task_id / "environment"
    if cand.is_dir():
        return cand
    return DATASET_ROOT / "tasks" / "en" / task_id / "environment"


def resolve_instruction_path(task_id: str, packet_dir: str | Path | None = None, lang: str = "en") -> Path:
    """Locate instruction.md under Harbor 1.4 layout (tasks/<lang>/<task_id>/instruction.md)
    with fallback to packet_dir/instruction.md or packet_dir/Instruction.md.
    """
    pdir = Path(packet_dir) if packet_dir is not None else get_task_packet_dir(task_id, lang=lang)
    candidates = [
        pdir.parent / "instruction.md",
        pdir / "instruction.md",
        pdir / "Instruction.md",
        pdir.parent / "Instruction.md",
    ]
    for c in candidates:
        if c.is_file():
            return c
    return candidates[0]


def load_task_instruction(task_id: str, packet_dir: str | Path | None = None, lang: str = "en") -> str:
    p = resolve_instruction_path(task_id, packet_dir=packet_dir, lang=lang)
    return p.read_text(encoding="utf-8") if p.is_file() else ""


def task_manifest_sha256(task_id: str, packet_dir: Path) -> str:
    h = hashlib.sha256()
    for p in (packet_dir.parent / "task.toml", resolve_instruction_path(task_id, packet_dir)):
        if p.is_file():
            h.update(p.read_bytes())
    return h.hexdigest()


def load_contract(task_id: str) -> dict[str, Any]:
    return read_json(CONTRACTS_DIR / f"{task_id}.json")


def load_ref_contract(task_id: str) -> dict[str, Any]:
    return read_json(CONTRACTS_DIR / f"{task_id}-reference.json")


def resolve_proof_path(ref_contract: dict[str, Any], key: str) -> Path:
    entry = ref_contract["proof"][key]
    return resolve_path(entry["path"])


def collect_family_candidates(
    family: str,
    task_ids: list[str] | None = None,
    systems: list[str] | None = None,
    submissions_dir: Path | None = None,
    lang: str = "en",
) -> list[dict[str, Any]]:
    """Discover candidate submissions under <submissions_dir>/<system>/<task_id>/result.mp4."""
    sub_root = submissions_dir or SUBMISSIONS_DIR
    f_tasks = task_ids if task_ids else get_family_tasks(family)
    if systems:
        sys_list = list(systems)
    elif sub_root.is_dir():
        sys_list = sorted(d.name for d in sub_root.iterdir() if d.is_dir() and not d.name.startswith("."))
    else:
        sys_list = []

    items: list[dict[str, Any]] = []
    for tid in sorted(f_tasks):
        packet_dir = get_task_packet_dir(tid, lang=lang)
        msha = task_manifest_sha256(tid, packet_dir)
        for sys_id in sys_list:
            cand_dir = sub_root / sys_id / tid
            vpath = cand_dir / "result.mp4"
            if vpath.is_file() and vpath.stat().st_size > 0:
                items.append({
                    "family": family,
                    "task_id": tid,
                    "system": sys_id,
                    "manifest_sha256": msha,
                    "packet_dir": str(packet_dir),
                    "status": "ready",
                    "video_path": str(vpath),
                    "delivery_dir": str(cand_dir),
                    "job_dir": str(cand_dir),
                    "candidate_sha256": sha256_file(vpath),
                })
            else:
                items.append({
                    "family": family,
                    "task_id": tid,
                    "system": sys_id,
                    "manifest_sha256": msha,
                    "packet_dir": str(packet_dir),
                    "status": "pending",
                    "video_path": None,
                    "delivery_dir": str(cand_dir),
                    "job_dir": str(cand_dir),
                    "candidate_sha256": None,
                })
    return items
