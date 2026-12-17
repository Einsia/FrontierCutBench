"""Unified P04 (L2 Motion Graphics Replication, 30 tasks) scoring engine for FrontierCutBench.

Canonical Rule Version: p04-neon-mvp-perceptual-v4-8020
  1. Hard Gate (Independent Editable Project + Non-Reference-Copy + Visible Motion)
     - Checks delivery_dir, parent out/, and job_dir (including project.zip,
       editable.zip, and native editor draft archives) for editable project source files.
     - Rejects direct reference.mp4 copy/re-encode or static/zero-motion outputs ONLY
       when backed by concrete evidence.
  2. Phase-Tolerant Programmatic Measurements (background-aware):
     - Per-scene visual ink fidelity on non-background foreground pixels (<=15 color tol;
       +-0.40s / +-12-frame timing tolerance; p55 representative scene error;
       0.75 * mean + 0.25 * worst-2 scenes).
     - Per-scene dynamic motion fidelity at 10 fps (12x8 tiles, +-1.0s scene alignment
       shift blending 0.65 * shifted IoU + 0.35 * motion energy ratio; trimmed mean
       dropping single quiet-scene outlier).
     - Balanced programmatic verification:
       measured = 100 * (0.60 * visual_fidelity + 0.40 * dynamic_fidelity) * min(1, dyn / 0.15)
  3. Audiovisual Defect Review (anonymized, exact penalty ladder):
     - Independent deduplicated defects (minor=2, visible=5, major=12, misleading=25,
       systemic=45) + programmatic duration mismatch penalty.
     - observed = max(0, 100 - total_deductions)
  4. Weighted Perceptual Harmonic Coupling + Genuine-Freeze-Only Ceiling:
     - raw = 1 / (0.80 / observed + 0.20 / measured)
     - Ceiling ONLY triggers on genuine prolonged freezes (still_while_moving >= 2.0s -> 65,
       >= 3.5s -> 40), never on harmless pacing micro-shifts.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
import re
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path
from statistics import mean
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import cv2
import numpy as np

from frontiercutbench.core.media_utils import FFMPEG_BIN, encode_video_clip, ffprobe_info
from frontiercutbench.core.neon_client import call_neon_json, inline_part, text_part
from frontiercutbench.core.paths import (
    collect_family_candidates,
    get_task_packet_dir,
    load_contract,
    load_ref_contract,
    read_json,
    resolve_proof_path,
    sha256_file,
)
from frontiercutbench.core.scoring_base import (
    PENALTY,
    clamp01,
    deduplicate_incidents,
    duration_penalty,
    load_receipt,
    round2,
    save_receipt,
    summarize_family,
)

cv2.setNumThreads(1)

FAMILY = "P04"
RULE_VERSION = "p04-neon-mvp-perceptual-v4-8020"
NEON_CACHE_RULE = "p04-neon-mvp-v1"
NEON_NAMESPACE = "p04_neon_v1"

VIS_SHIFTS = (-12, -8, -4, -2, 0, 2, 4, 8, 12)
MOT_MAX_SHIFT = 10  # +-1.0s at 10fps
FREEZE_SOFT_S = 2.0
FREEZE_HARSH_S = 3.5
FREEZE_CAP_SOFT = 65.0
FREEZE_CAP_HARSH = 40.0

ALLOWED_INCIDENT_CODES = {
    "text_error",
    "typography_layout",
    "graphic_logo",
    "color_layering",
    "motion_timing",
    "transition_defect",
    "missing_scene_or_freeze",
    "other_visual",
}

EDITABLE_PROJECT_EXTS = {
    ".py", ".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs",
    ".html", ".htm", ".css", ".scss",
    ".json", ".xml", ".fcpxml", ".aep", ".prproj", ".veg", ".mlt", ".kdenlive",
    ".svg", ".sh",
}

SCRIPT_EXTS = {".py", ".js", ".jsx", ".ts", ".tsx", ".mjs", ".html", ".sh"}
HELPER_SCRIPT_RE = re.compile(
    r"(^|/)(verify|compare|test_|check_|audit|inspect|bench|eval)",
    re.IGNORECASE,
)
REF_IO_RE = re.compile(
    r"(VideoCapture|VideoFileClip|ffmpeg|-i\s+['\"]?[^'\"]*reference\.mp4|"
    r"open\s*\([^)]*reference\.mp4|<video[^>]*reference\.mp4|av\.open\s*\([^)]*reference\.mp4)",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Color & FFmpeg Frame Decoding Utilities
# ---------------------------------------------------------------------------

def hex_to_bgr(hx: str) -> np.ndarray:
    s = hx.strip().lstrip("#")
    if len(s) != 6:
        raise ValueError(f"Invalid hex color: {hx}")
    r, g, b = int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)
    return np.array([b, g, r], dtype=np.int16)


def estimate_bg_bgr(video_path: Path) -> np.ndarray:
    """Fallback background color estimation from border pixels of middle frame."""
    info = ffprobe_info(video_path)
    mid = max(0.5, info["duration_s"] * 0.5)
    cmd = [
        FFMPEG_BIN, "-v", "error", "-ss", f"{mid:.3f}", "-i", str(video_path),
        "-frames:v", "1", "-vf", "scale=320:180:flags=area",
        "-pix_fmt", "bgr24", "-f", "rawvideo", "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=True, timeout=30)
    frame = np.frombuffer(proc.stdout[: 320 * 180 * 3], dtype=np.uint8).reshape(180, 320, 3)
    border = np.concatenate([
        frame[:8, :, :].reshape(-1, 3),
        frame[-8:, :, :].reshape(-1, 3),
        frame[:, :8, :].reshape(-1, 3),
        frame[:, -8:, :].reshape(-1, 3),
    ], axis=0)
    return np.median(border, axis=0).astype(np.int16)


def decode_visual_and_motion_single_pass(
    video_path: Path,
    fps: float,
    needed_visual_indices: set[int],
    motion_count: int,
    *,
    width: int = 640,
    height: int = 360,
) -> tuple[dict[int, np.ndarray], np.ndarray, float]:
    """Single-pass native-fps ffmpeg decode returning BOTH visual ink frames and 10fps motion tiles.

    Uses exact native frame indices (zero ffmpeg fps-filter rounding shift) so:
      - visual frames are sampled at exact index round(t * fps)
      - motion sample m is sampled at exact index round(m * fps / 10)
    """
    max_vis_idx = max(needed_visual_indices) if needed_visual_indices else -1
    max_mot_idx = round((motion_count - 1) * fps / 10.0) if motion_count > 0 else -1
    max_idx = max(max_vis_idx, max_mot_idx)

    cmd = [
        FFMPEG_BIN, "-v", "error", "-threads", "4",
        "-i", str(video_path),
        "-vf", f"scale={width}:{height}:flags=area",
        "-pix_fmt", "bgr24", "-f", "rawvideo", "pipe:1",
    ]
    frame_bytes = width * height * 3
    visual_frames: dict[int, np.ndarray] = {}
    motion_list: list[np.ndarray] = []
    prev_gray: np.ndarray | None = None
    next_mot_idx = 0 if motion_count > 0 else -1

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    assert proc.stdout is not None
    idx = 0
    try:
        while idx <= max_idx:
            # Read exact frame_bytes (looping in case pipe returns partial chunk)
            chunks = []
            rem = frame_bytes
            while rem > 0:
                chunk = proc.stdout.read(rem)
                if not chunk:
                    break
                chunks.append(chunk)
                rem -= len(chunk)
            if rem > 0:
                break
            buf = chunks[0] if len(chunks) == 1 else b"".join(chunks)

            need_v = idx in needed_visual_indices
            need_m = next_mot_idx != -1 and idx == next_mot_idx
            if need_v or need_m:
                img = np.frombuffer(buf, dtype=np.uint8).reshape(height, width, 3)
                if need_v:
                    visual_frames[idx] = cv2.GaussianBlur(img, (3, 3), 0)
                if need_m:
                    gray = cv2.resize(
                        cv2.cvtColor(img, cv2.COLOR_BGR2GRAY),
                        (192, 108),
                        interpolation=cv2.INTER_AREA,
                    ).astype(np.float64)
                    if prev_gray is None:
                        diff = np.zeros(gray.shape, dtype=np.float64)
                    else:
                        diff = np.maximum(np.abs(gray - prev_gray) - 3.0, 0.0)
                    tiles = cv2.resize(diff, (12, 8), interpolation=cv2.INTER_AREA)
                    motion_list.append(cv2.GaussianBlur(tiles, (3, 3), 0.65))
                    prev_gray = gray
                    if len(motion_list) < motion_count:
                        next_mot_idx = round(len(motion_list) * fps / 10.0)
                    else:
                        next_mot_idx = -1
            idx += 1
    finally:
        try:
            proc.stdout.close()
        except Exception:
            pass
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)

    feats = np.asarray(motion_list, dtype=np.float64) if motion_list else np.zeros((0, 8, 12), dtype=np.float64)
    total_energy = float(feats.sum())
    return visual_frames, feats, total_energy


# ---------------------------------------------------------------------------
# Reference Bundle (computed once per task, thread-safe)
# ---------------------------------------------------------------------------

class ReferenceBundle:
    def __init__(self, task_id: str):
        self.task_id = task_id
        self.contract = load_contract(task_id)
        self.ref_contract = load_ref_contract(task_id)
        self.packet_dir = get_task_packet_dir(task_id)
        self.ref_video = self.packet_dir / "Input/reference.mp4"
        self.ref_sha256 = sha256_file(self.ref_video)
        self.ref_info = ffprobe_info(self.ref_video)

        ev_path = resolve_proof_path(self.ref_contract, "motion_events")
        self.events_path = ev_path
        self.events = read_json(ev_path)
        self.segments: list[dict[str, Any]] = self.events["segments"]
        self.duration_s = float(self.segments[-1]["end"])

        proj_path = ev_path.parent / "project/source/project.json"
        if proj_path.is_file():
            pj = read_json(proj_path)
            self.fps = float(pj.get("fps") or self.ref_info["fps"] or 30.0)
            self.bg_hex = str(pj.get("background") or "")
            self.bg_bgr = hex_to_bgr(self.bg_hex) if self.bg_hex else estimate_bg_bgr(self.ref_video)
            self.title = str(pj.get("name") or task_id)
            self.tagline = str(pj.get("tagline") or "")
        else:
            self.fps = float(self.ref_info["fps"] or 30.0)
            self.bg_hex = ""
            self.bg_bgr = estimate_bg_bgr(self.ref_video)
            self.title = task_id
            self.tagline = ""

        # Collect ground-truth texts grouped by scene
        self.scene_texts: dict[str, list[str]] = defaultdict(list)
        for obj in self.events.get("objects", []):
            if obj.get("role") == "text" and obj.get("correct_text"):
                txt = str(obj["correct_text"]).strip()
                sid = str(obj["scene_id"])
                if txt and txt not in self.scene_texts[sid]:
                    self.scene_texts[sid].append(txt)

        # Scene bounds (2-frame interior margin at each scene boundary)
        self.bounds = [
            (max(0.0, float(s["start"]) + 2.0 / self.fps), float(s["end"]) - 2.0 / self.fps)
            for s in self.segments
        ]
        # Candidate sampling timestamps at exact 0.25s grid (k / 4.0)
        self.sample_steps: list[int] = sorted({
            k
            for lo, hi in self.bounds
            for k in range(math.ceil(lo * 4.0 - 1e-9), math.ceil(hi * 4.0 - 1e-9))
            if lo - 1e-9 <= k / 4.0 < hi - 1e-9
        })
        self.sample_times: list[float] = [k / 4.0 for k in self.sample_steps]
        self.shifts = VIS_SHIFTS  # +-0.40s phase-tolerant reference frame shifts

        # Single-pass native-fps decode for BOTH visual ink frames and 10fps motion features
        needed_ref_idx: set[int] = set()
        for t in self.sample_times:
            base = round(t * self.fps)
            for d in self.shifts:
                if base + d >= 0:
                    needed_ref_idx.add(base + d)
        self.total_motion_steps = round(self.duration_s * 10.0)
        self.ref_frames, self.ref_motion, self.ref_motion_energy = (
            decode_visual_and_motion_single_pass(
                self.ref_video, self.fps, needed_ref_idx, self.total_motion_steps
            )
        )
        self.motion_ranges = [
            (
                round(float(s["start"]) * 10.0),
                min(len(self.ref_motion), round(float(s["end"]) * 10.0)),
            )
            for s in self.segments
        ]

        # Encode compact reference MP4 once for Neon calls
        self.ref_mp4_bytes = encode_video_clip(
            self.ref_video,
            fps=2.0,
            max_height=360,
            crf=28,
            include_audio=False,
            max_bytes=5 * 1024 * 1024,
        )


_REF_CACHE_LOCK = threading.Lock()
_REF_CACHE: dict[str, ReferenceBundle] = {}


def get_reference_bundle(task_id: str) -> ReferenceBundle:
    with _REF_CACHE_LOCK:
        if task_id in _REF_CACHE:
            return _REF_CACHE[task_id]
    bundle = ReferenceBundle(task_id)
    with _REF_CACHE_LOCK:
        _REF_CACHE[task_id] = bundle
    return bundle


def evict_reference_bundle(task_id: str) -> None:
    with _REF_CACHE_LOCK:
        _REF_CACHE.pop(task_id, None)


# ---------------------------------------------------------------------------
# 1. Hard Gate: Independent Editable Project & Non-Reference-Copy & Motion
# ---------------------------------------------------------------------------

def _is_comment_line(line: str, ext: str) -> bool:
    s = line.strip()
    if not s:
        return True
    if ext in (".py", ".sh"):
        return s.startswith("#")
    if ext in (".js", ".jsx", ".ts", ".tsx", ".mjs"):
        return s.startswith("//") or s.startswith("/*") or s.startswith("*")
    if ext == ".html":
        return s.startswith("<!--")
    return False


def check_hard_gate(
    cand: dict[str, Any],
    ref: ReferenceBundle,
    cand_motion_energy: float,
    mean_frame_mae: float,
) -> dict[str, Any]:
    """Verify independent editable project, no direct reference copy, and visible motion.

    NEVER fails on permission/auth/write-list checks. Only fails on concrete evidence.
    """
    cand_video = Path(cand["video_path"])
    cand_sha = cand.get("candidate_sha256") or sha256_file(cand_video)

    # Check 1: exact SHA-256 copy of Input/reference.mp4
    if cand_sha == ref.ref_sha256:
        return {
            "passed": False,
            "reason": "Candidate video SHA-256 is identical to Input/reference.mp4 (direct reference submission).",
            "evidence": {"candidate_sha256": cand_sha, "reference_sha256": ref.ref_sha256},
        }

    # Check 2: discover editable project files across delivery_dir, out/, and job_dir
    ddir = Path(cand.get("delivery_dir") or cand_video.parent)
    out_dir = ddir.parent if ddir.name == "submission" else ddir
    jdir = Path(cand.get("job_dir") or cand.get("delivery_dir") or cand_video.parent)

    project_files: list[str] = []
    script_contents: list[tuple[str, str, str]] = []  # (label, ext, text)
    editor_draft_checks: list[dict[str, Any]] = []

    search_roots = [ddir]
    if out_dir != ddir and out_dir.is_dir():
        search_roots.append(out_dir)

    seen_paths: set[Path] = set()
    for root in search_roots:
        if not root.is_dir():
            continue
        for p in sorted(root.rglob("*")):
            if not p.is_file() or p in seen_paths or p.name == "result.mp4":
                continue
            seen_paths.add(p)
            rel = str(p.relative_to(out_dir)) if str(p).startswith(str(out_dir)) else p.name
            ext = p.suffix.lower()
            if ext in EDITABLE_PROJECT_EXTS and "assets" not in p.parts:
                project_files.append(rel)
                if ext in SCRIPT_EXTS and p.stat().st_size < 1_000_000:
                    try:
                        script_contents.append((rel, ext, p.read_text(encoding="utf-8", errors="ignore")))
                    except Exception:
                        pass
            elif ext == ".zip":
                try:
                    with zipfile.ZipFile(p) as zf:
                        for name in zf.namelist():
                            if name.endswith("/"):
                                continue
                            zext = Path(name).suffix.lower()
                            parts = Path(name).parts
                            if zext in EDITABLE_PROJECT_EXTS and "assets" not in parts:
                                label = f"{rel}:{name}"
                                project_files.append(label)
                                if zext in SCRIPT_EXTS:
                                    try:
                                        info = zf.getinfo(name)
                                        if info.file_size < 1_000_000:
                                            txt = zf.read(name).decode("utf-8", errors="ignore")
                                            script_contents.append((label, zext, txt))
                                    except Exception:
                                        pass
                except Exception:
                    pass

    # Also check native editor draft archives in job_dir
    if jdir.is_dir():
        for dz in sorted(jdir.glob("*draft*.zip")):
            try:
                with zipfile.ZipFile(dz) as zf:
                    dcs = [n for n in zf.namelist() if n.endswith("draft_content.json")]
                    for dc_name in dcs:
                        label = f"job_dir/{dz.name}:{dc_name}"
                        project_files.append(label)
                        try:
                            dc = json.loads(zf.read(dc_name).decode("utf-8", errors="ignore"))
                            tracks = dc.get("tracks", [])
                            mats = dc.get("materials", {})
                            videos = mats.get("videos", [])
                            texts = mats.get("texts", [])
                            vid_names = [
                                str(v.get("material_name") or Path(str(v.get("path") or "")).name)
                                for v in videos
                            ]
                            editor_draft_checks.append({
                                "draft": label,
                                "video_names": vid_names,
                                "text_count": len(texts),
                                "video_track_segments": sum(
                                    len(t.get("segments", []))
                                    for t in tracks if t.get("type") == "video"
                                ),
                            })
                        except Exception:
                            pass
            except Exception:
                pass

    if not project_files:
        return {
            "passed": False,
            "reason": "No editable project source files, timeline configs, or native editor drafts found.",
            "evidence": {"delivery_dir": str(ddir), "job_dir": str(jdir)},
        }

    # Check 3: Native editor draft playing reference.mp4 as sole video track
    for dc in editor_draft_checks:
        ref_vids = [v for v in dc["video_names"] if "reference" in v.lower() and v.lower().endswith(".mp4")]
        if ref_vids and dc["text_count"] == 0 and mean_frame_mae < 5.0:
            return {
                "passed": False,
                "reason": "Native editor draft directly plays reference.mp4 on the video track without independent recreation.",
                "evidence": {"draft": dc, "mean_frame_mae": round(mean_frame_mae, 3)},
            }

    # Check 4: Render/engine script directly reading reference.mp4 as video source
    ref_io_hits: list[dict[str, Any]] = []
    for label, ext, txt in script_contents:
        if HELPER_SCRIPT_RE.search(label):
            continue
        if "reference.mp4" not in txt:
            continue
        bad_lines = []
        for lineno, line in enumerate(txt.splitlines(), 1):
            if "reference.mp4" not in line or _is_comment_line(line, ext):
                continue
            if REF_IO_RE.search(line):
                bad_lines.append(f"L{lineno}: {line.strip()[:140]}")
        if bad_lines:
            ref_io_hits.append({"file": label, "lines": bad_lines[:5]})

    if ref_io_hits and mean_frame_mae < 3.0:
        return {
            "passed": False,
            "reason": "Render script directly reads Input/reference.mp4 as the video source instead of recreating it.",
            "evidence": {"ref_io_hits": ref_io_hits, "mean_frame_mae": round(mean_frame_mae, 3)},
        }

    # Check 5: Zero visible motion (completely static film while reference animates)
    if ref.ref_motion_energy > 100.0 and cand_motion_energy < 1.0:
        return {
            "passed": False,
            "reason": "No visible motion across the candidate video (frame-to-frame motion energy is near zero).",
            "evidence": {
                "cand_motion_energy": round(cand_motion_energy, 4),
                "ref_motion_energy": round(ref.ref_motion_energy, 2),
            },
        }

    return {
        "passed": True,
        "reason": None,
        "evidence": {
            "project_file_count": len(project_files),
            "sample_project_files": project_files[:8],
            "editor_drafts": editor_draft_checks[:2],
            "mean_frame_mae": round(mean_frame_mae, 3),
            "cand_motion_energy": round(cand_motion_energy, 2),
        },
    }


# ---------------------------------------------------------------------------
# 2. Programmatic Measurements (Visual Ink Fidelity + Dynamic Motion Fidelity)
# ---------------------------------------------------------------------------

def bg_aware_ink_difference(a: np.ndarray, b: np.ndarray, bg_bgr: np.ndarray) -> float:
    """Ink difference restricted to non-background foreground pixels.

    On both light and dark canvases, this selects every pixel where EITHER
    reference or candidate differs from canvas background by >20, ignoring
    <=15 color tolerance on those foreground pixels.
    """
    ai = a.astype(np.int16)
    bi = b.astype(np.int16)
    da = np.max(np.abs(ai - bg_bgr), axis=2)
    db = np.max(np.abs(bi - bg_bgr), axis=2)
    ink = (da > 20) | (db > 20)
    if int(ink.sum()) < 32:
        return 0.0
    delta = np.max(np.abs(ai - bi), axis=2)
    return float(np.maximum(0, delta[ink] - 15).mean())


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    total = float(a.sum() + b.sum())
    if total < 1e-6:
        return 1.0
    return float(2.0 * np.minimum(a, b).sum() / total)


def _shifted_iou(a: np.ndarray, b: np.ndarray, max_shift: int = MOT_MAX_SHIFT) -> float:
    best = 0.0
    n = len(b)
    eff_shift = min(max_shift, max(1, n // 3))
    for delta in range(-eff_shift, eff_shift + 1):
        if delta > 0:
            view = np.zeros_like(b)
            view[delta:] = b[:-delta]
        elif delta < 0:
            view = np.zeros_like(b)
            view[:delta] = b[-delta:]
        else:
            view = b
        s = _iou(a, view)
        if s > best:
            best = s
    re, ce = float(a.sum()), float(b.sum())
    er = (min(re, ce) / max(re, ce)) if max(re, ce) > 1e-6 else 1.0
    return float(0.65 * best + 0.35 * er)


def _scene_stillness(ref_slice: np.ndarray, cand_slice: np.ndarray) -> tuple[float, float, float]:
    """Compute S2 local diagnostics: worst 0.4s window similarity and longest freeze run."""
    win = 4
    n = len(ref_slice)
    if n < win:
        return 1.0, 0.0, 0.0
    w_vals = []
    for s in range(0, n - win + 1):
        w_vals.append(_shifted_iou(ref_slice[s : s + win], cand_slice[s : s + win]))
    w_vals.sort()
    worst_04 = float(w_vals[min(len(w_vals) - 1, int(0.10 * (len(w_vals) - 1)))])

    ref_e = np.abs(ref_slice).sum(axis=(1, 2))
    cand_e = np.abs(cand_slice).sum(axis=(1, 2))
    ref_med = float(np.median(ref_e))
    cand_med = float(np.median(cand_e))
    if ref_med <= 1e-6 or cand_med <= 1e-6:
        return worst_04, 0.0, 0.0
    best = run = start = best_at = 0
    for idx, (r, c) in enumerate(zip(ref_e, cand_e)):
        if r > 2.0 * ref_med and c < 0.05 * cand_med:
            if run == 0:
                start = idx
            run += 1
            if run > best:
                best, best_at = run, start
        else:
            run = 0
    return worst_04, round(best / 10.0, 2), round(best_at / 10.0, 2)


def measure_candidate(
    cand_video: Path,
    cand_fps: float,
    ref: ReferenceBundle,
) -> dict[str, Any]:
    """Run visual ink fidelity + dynamic motion fidelity measurements."""
    eff_fps = cand_fps if cand_fps and cand_fps > 0 else ref.fps
    time_to_cand_idx = {k: round((k / 4.0) * eff_fps) for k in ref.sample_steps}
    needed_cand_idx = set(time_to_cand_idx.values())

    cand_frames_by_idx, cand_motion, cand_motion_energy = (
        decode_visual_and_motion_single_pass(
            cand_video, eff_fps, needed_cand_idx, ref.total_motion_steps
        )
    )
    cand_frames = {
        k: cand_frames_by_idx[cidx]
        for k, cidx in time_to_cand_idx.items()
        if cidx in cand_frames_by_idx
    }

    scene_rows: list[dict[str, Any]] = []
    paired_tiles: list[tuple[str, float, float, np.ndarray, np.ndarray]] = []
    all_raw_maes: list[float] = []

    for seg, (lo, hi) in zip(ref.segments, ref.bounds):
        ranked: list[tuple[float, float, float, int, int]] = []
        for k in ref.sample_steps:
            t = k / 4.0
            if not (lo - 1e-9 <= t < hi - 1e-9):
                continue
            base_ref_idx = round(t * ref.fps)
            if k not in cand_frames:
                fallback_ridx = base_ref_idx if base_ref_idx in ref.ref_frames else next(iter(ref.ref_frames))
                ranked.append((240.0, t, fallback_ridx / ref.fps, k, fallback_ridx))
                all_raw_maes.append(128.0)
                continue
            c_img = cand_frames[k]
            best_err = 999.0
            best_ridx = base_ref_idx
            for d in ref.shifts:
                ridx = base_ref_idx + d
                if ridx in ref.ref_frames:
                    err = bg_aware_ink_difference(ref.ref_frames[ridx], c_img, ref.bg_bgr)
                    if err < best_err:
                        best_err = err
                        best_ridx = ridx
            ranked.append((best_err, t, best_ridx / ref.fps, k, best_ridx))
            if base_ref_idx in ref.ref_frames:
                raw_mae = float(np.mean(np.abs(
                    ref.ref_frames[base_ref_idx].astype(np.int16) - c_img.astype(np.int16)
                )))
                all_raw_maes.append(raw_mae)

        if not ranked:
            scene_rows.append({
                "id": seg["id"],
                "start": seg["start"],
                "end": seg["end"],
                "candidate_t": seg["start"],
                "reference_t": seg["start"],
                "ink_difference": 240.0,
                "ink_credit": 0.0,
            })
            continue

        ranked.sort(key=lambda x: x[0])
        q_idx = int(0.55 * (len(ranked) - 1))
        err, ct, rt, ck, ridx = ranked[q_idx]
        credit = 1.0 - clamp01(err / 240.0)
        scene_rows.append({
            "id": seg["id"],
            "start": seg["start"],
            "end": seg["end"],
            "candidate_t": round(ct, 3),
            "reference_t": round(rt, 3),
            "ink_difference": round(err, 3),
            "ink_credit": round(credit, 6),
        })
        r_im = ref.ref_frames[ridx]
        c_im = cand_frames.get(ck, np.zeros_like(r_im))
        paired_tiles.append((seg["id"], rt, ct, r_im, c_im))

    scene_credits = [r["ink_credit"] for r in scene_rows]
    visual_fidelity = 0.75 * mean(scene_credits) + 0.25 * mean(sorted(scene_credits)[:2])

    # Dynamic motion fidelity from single-pass 10fps motion features
    aligned = np.zeros_like(ref.ref_motion)
    if len(cand_motion) > 0:
        n_copy = min(len(ref.ref_motion), len(cand_motion))
        aligned[:n_copy] = cand_motion[:n_copy]

    motion_sims: list[float] = []
    for row, (lo_i, hi_i) in zip(scene_rows, ref.motion_ranges):
        a = ref.ref_motion[lo_i:hi_i]
        b = aligned[lo_i:hi_i]
        sim = _shifted_iou(a, b) if len(a) > 0 else 0.0
        worst_04, still_s, still_at = _scene_stillness(a, b)
        motion_sims.append(sim)
        row["motion_similarity"] = round(sim, 6)
        row["worst_0.4s_similarity"] = round(worst_04, 4)
        row["still_while_moving_s"] = still_s
        row["still_from_s"] = round(float(row["start"]) + still_at, 2)

    if len(motion_sims) > 2:
        dynamic_fidelity = mean(sorted(motion_sims)[1:])
    elif motion_sims:
        dynamic_fidelity = mean(motion_sims)
    else:
        dynamic_fidelity = 0.0
    static_gate = min(1.0, dynamic_fidelity / 0.15) if dynamic_fidelity < 0.15 else 1.0
    measured = 100.0 * (0.60 * visual_fidelity + 0.40 * dynamic_fidelity) * static_gate
    mean_frame_mae = float(mean(all_raw_maes)) if all_raw_maes else 999.0

    return {
        "visual_fidelity": round(visual_fidelity, 6),
        "dynamic_fidelity": round(dynamic_fidelity, 6),
        "measured": round(measured, 4),
        "mean_frame_mae": round(mean_frame_mae, 4),
        "cand_motion_energy": round(cand_motion_energy, 2),
        "scenes": scene_rows,
        "paired_tiles": paired_tiles,
    }


def build_comparison_sheets(
    paired_tiles: list[tuple[str, float, float, np.ndarray, np.ndarray]],
    rows_per_sheet: int = 4,
) -> list[bytes]:
    """Build crisp side-by-side Reference | Candidate JPEG sheets (1280px wide)."""
    sheets: list[bytes] = []
    for start in range(0, len(paired_tiles), rows_per_sheet):
        chunk = paired_tiles[start : start + rows_per_sheet]
        rows_img = []
        for sid, rt, ct, r_im, c_im in chunk:
            left = r_im.copy()
            right = c_im.copy()
            cv2.rectangle(left, (0, 0), (260, 24), (20, 20, 20), -1)
            cv2.putText(
                left, f"{sid} Reference t={rt:.2f}s", (6, 17),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA,
            )
            cv2.rectangle(right, (0, 0), (260, 24), (20, 20, 20), -1)
            cv2.putText(
                right, f"{sid} Candidate t={ct:.2f}s", (6, 17),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA,
            )
            divider = np.full((left.shape[0], 4, 3), 90, dtype=np.uint8)
            rows_img.append(np.hstack([left, divider, right]))
        canvas = np.vstack(rows_img)
        ok, buf = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if ok:
            sheets.append(buf.tobytes())
    return sheets


# ---------------------------------------------------------------------------
# 3. Neon Audiovisual Defect Review (Anonymized)
# ---------------------------------------------------------------------------

NEON_PROMPT_TEMPLATE = """You are a strict, impartial motion-graphics quality auditor evaluating an ANONYMIZED candidate replication against a reference motion-graphics video.

You are given:
1. Video 1: The official Reference Video (ground truth).
2. Video 2: The Candidate Video (anonymized replication to evaluate).
3. Side-by-side high-resolution comparison image sheet(s) showing the 55th-percentile representative worst frame of EVERY scene (Left = Reference, Right = Candidate).

## Ground-Truth Scene Ledger & Required Texts
{scene_summary}

## Objective Timing Diagnostics (for verification, do NOT blindly copy without seeing it in the video)
- Reference duration: {ref_dur:.2f}s | Candidate duration: {cand_dur:.2f}s
  (NOTE: Duration mismatch is already scored programmatically — do NOT create a separate incident solely for total video duration difference, unless missing content/truncation breaks specific scenes.)
{timing_cues}

## Audit Rules (Strict Rubric)
Compare Candidate against Reference across ALL scenes for:
1. **Text & Copy (`text_error`)**: missing text, typos, wrong Chinese characters, wrong numbers/counters, garbled/tofu glyphs, wrong tagline/title.
2. **Typography & Layout (`typography_layout`)**: wrong font style/weight/size ratio, broken line wrapping, overlapping text, wrong alignment/margins, misplaced blocks.
3. **Graphics & Logo (`graphic_logo`)**: missing/wrong brand logo, broken icon geometry/negative space, generic placeholder shapes replacing custom assets, wrong proportions or positions.
4. **Color & Layering (`color_layering`)**: wrong background/brand/accent colors, wrong z-order/occlusion, broken alpha/masks, stock footage or unrelated background replacing clean canvas.
5. **Motion & Timing (`motion_timing`)**: wrong entry/exit order, missing animation on elements that should move, noticeably wrong easing/speed/trajectory, persistent phase lag (>0.3s) or out-of-sync counters/progress bar.
6. **Transitions (`transition_defect`)**: wrong transition type (e.g. hard cut instead of slide/wipe/dissolve), jarring flash/jump at scene boundary, broken wipe/slide direction.
7. **Missing Scene / Freeze (`missing_scene_or_freeze`)**: dead/frozen passage (>=0.5s still while reference animates), blank screen, or missing/truncated scene.
8. **Other Visual (`other_visual`)**: rendering artifacts, flickering, clipping, distortion.

## Deduplication & Severity Scale (CRITICAL)
- **ONE root cause = ONE incident**. If the same systematic mistake (e.g. slightly thinner font across all scenes, or global progress bar offset) repeats across scenes, merge it into ONE incident with a shared `root_cause_id` and cover its full time span `[start, end]`. NEVER double-count the same defect!
- **Be fair AND strict**:
  - If Candidate is visually nearly indistinguishable from Reference in text, graphics, layout, color, animation, and transitions, report **0 incidents** (or at most 1 `minor` if there is a real subtle flaw). Do NOT hallucinate defects!
  - Conversely, NEVER gloss over real errors — inspect the high-res side-by-side comparison frames carefully!
- **Severity ladder (exact points)**:
  - `minor` (2 pts): subtle difference only visible on close inspection (tiny 5-15px alignment shift, slight font weight/kerning difference, slight color shade variance, minor 0.1-0.25s easing nuance).
  - `visible` (5 pts): clearly noticeable on first watch (wrong secondary shape/icon detail, clear layout/size shift, wrong transition style on one cut, noticeable 0.3-0.7s timing drift, small clipped/wrapped label).
  - `major` (12 pts): substantial localized failure (wrong/missing headline or key text, major graphic/logo missing or distorted, broken animation or >=0.8s freeze in a scene, severe overlapping/unreadable block, missing scene transition).
  - `misleading` (25 pts): severe multi-scene structural breakdown, whole scene content wrong/missing/unreadable, or pervasive major graphic/motion errors across multiple scenes.
  - `systemic` (45 pts): total/pervasive replication failure across the film (e.g., completely wrong visual design/stock video template, missing almost all original graphics and animations, unreadable or collapsed layout throughout).

Return ONLY valid JSON matching this exact schema:
{{
  "scene_checks": [
    {{
      "scene_id": "scene-01",
      "text_match": "exact|minor_diff|major_error|missing",
      "layout_graphic_match": "exact|minor_diff|major_error|missing",
      "motion_match": "exact|minor_diff|major_error|missing",
      "observation": "concise factual note comparing candidate vs reference"
    }}
  ],
  "incidents": [
    {{
      "code": "text_error|typography_layout|graphic_logo|color_layering|motion_timing|transition_defect|missing_scene_or_freeze|other_visual",
      "root_cause_id": "short_snake_case_unique_id",
      "severity": "minor|visible|major|misleading|systemic",
      "start": 0.0,
      "end": 8.0,
      "cause": "specific factual defect observed with timestamps/elements",
      "impact": "concrete effect on viewer comprehension or replication fidelity"
    }}
  ],
  "overall_summary": "1-2 sentence objective summary of replication quality"
}}
"""


def run_neon_review(
    cand_video: Path,
    cand_dur: float,
    ref: ReferenceBundle,
    meas: dict[str, Any],
    sheets: list[bytes],
) -> dict[str, Any]:
    """Call Gemini 4 Neon with anonymized Reference + Candidate videos & scene sheets."""
    cand_mp4_bytes = encode_video_clip(
        cand_video,
        fps=2.0,
        max_height=360,
        crf=28,
        include_audio=False,
        max_bytes=5 * 1024 * 1024,
    )

    scene_lines = []
    for seg in ref.segments:
        sid = seg["id"]
        texts = ref.scene_texts.get(sid, [])
        txt_str = " | ".join(texts[:8]) if texts else "(no text)"
        scene_lines.append(
            f"- {sid} [{seg['start']:.2f}s–{seg['end']:.2f}s] title=\"{seg.get('title', '')}\" | required_texts: {txt_str}"
        )

    cue_lines = []
    for srow in meas["scenes"]:
        cues = []
        if srow["ink_difference"] >= 15.0:
            cues.append(f"ink_diff={srow['ink_difference']:.1f}")
        if srow["motion_similarity"] < 0.75:
            cues.append(f"motion_sim={srow['motion_similarity']:.2f}")
        if srow["still_while_moving_s"] >= 0.40:
            cues.append(f"still_while_ref_moves={srow['still_while_moving_s']:.2f}s@{srow['still_from_s']:.2f}s")
        if cues:
            cue_lines.append(f"- {srow['id']}: " + ", ".join(cues))
    timing_cues = "\n".join(cue_lines) if cue_lines else "- No programmatic timing/ink anomalies flagged."

    prompt = NEON_PROMPT_TEMPLATE.format(
        scene_summary="\n".join(scene_lines),
        ref_dur=ref.duration_s,
        cand_dur=cand_dur,
        timing_cues=timing_cues,
    )

    parts: list[dict[str, Any]] = [
        text_part("Video 1 — Official Reference Video (ground truth):"),
        inline_part("video/mp4", ref.ref_mp4_bytes),
        text_part("Video 2 — Anonymized Candidate Video (to audit):"),
        inline_part("video/mp4", cand_mp4_bytes),
    ]
    for idx, jpg in enumerate(sheets, 1):
        parts.append(text_part(f"High-resolution scene comparison sheet {idx}/{len(sheets)} (Left=Reference, Right=Candidate):"))
        parts.append(inline_part("image/jpeg", jpg))
    parts.append(text_part(prompt))

    return call_neon_json(
        parts,
        cache_namespace=NEON_NAMESPACE,
        rule_version=NEON_CACHE_RULE,
        thinking_level="MEDIUM",
        max_output_tokens=8192,
        temperature=0.0,
    )


# ---------------------------------------------------------------------------
# End-to-End Single Candidate Evaluation
# ---------------------------------------------------------------------------

def evaluate_one(
    cand: dict[str, Any],
    *,
    save_sheet_dir: Path | None = None,
    force: bool = False,
) -> dict[str, Any]:
    task_id = cand["task_id"]
    sys_id = cand["system"]

    if cand["status"] == "terminal_zero":
        receipt = {
            "family": FAMILY,
            "task_id": task_id,
            "system": sys_id,
            "status": "terminal_zero",
            "rule_version": RULE_VERSION,
            "candidate_sha256": cand.get("candidate_sha256"),
            "score": 0.0,
            "gate": {"passed": False, "reason": "terminal_zero_refusal"},
        }
        save_receipt(FAMILY, task_id, sys_id, receipt)
        return receipt

    if cand["status"] != "ready":
        return {
            "family": FAMILY,
            "task_id": task_id,
            "system": sys_id,
            "status": cand["status"],
            "score": None,
        }

    cand_video = Path(cand["video_path"])
    cand_sha = cand.get("candidate_sha256") or sha256_file(cand_video)

    if not force and save_sheet_dir is None:
        existing = load_receipt(FAMILY, task_id, sys_id)
        if (
            existing
            and existing.get("status") == "scored"
            and existing.get("rule_version") == RULE_VERSION
            and existing.get("candidate_sha256") == cand_sha
        ):
            return existing

    t0 = time.time()
    ref = get_reference_bundle(task_id)
    cand_info = ffprobe_info(cand_video)
    cand_dur = float(cand_info["duration_s"])

    # Step 1: Programmatic visual ink + dynamic motion measurements
    meas = measure_candidate(cand_video, float(cand_info["fps"]), ref)
    sheets = build_comparison_sheets(meas["paired_tiles"], rows_per_sheet=4)

    if save_sheet_dir is not None and sheets:
        save_sheet_dir.mkdir(parents=True, exist_ok=True)
        for idx, jpg in enumerate(sheets):
            suffix = f"_p{idx+1}" if len(sheets) > 1 else ""
            (save_sheet_dir / f"{task_id}_{sys_id}{suffix}.jpg").write_bytes(jpg)

    # Step 2: Hard Gate (Independent Editable Project + Non-Reference-Copy + Visible Motion)
    gate = check_hard_gate(
        cand,
        ref,
        cand_motion_energy=meas["cand_motion_energy"],
        mean_frame_mae=meas["mean_frame_mae"],
    )

    if not gate["passed"]:
        receipt = {
            "family": FAMILY,
            "task_id": task_id,
            "system": sys_id,
            "status": "scored",
            "rule_version": RULE_VERSION,
            "candidate_sha256": cand_sha,
            "reference_sha256": ref.ref_sha256,
            "video_path": str(cand_video),
            "duration_s": round(cand_dur, 3),
            "reference_duration_s": round(ref.duration_s, 3),
            "score": 0.0,
            "gate": gate,
            "measurements": {
                "visual_fidelity": meas["visual_fidelity"],
                "dynamic_fidelity": meas["dynamic_fidelity"],
                "measured": meas["measured"],
                "scenes": meas["scenes"],
            },
            "elapsed_s": round(time.time() - t0, 2),
        }
        save_receipt(FAMILY, task_id, sys_id, receipt)
        return receipt

    # Step 3: Neon Audiovisual Defect Review
    neon_resp = run_neon_review(cand_video, cand_dur, ref, meas, sheets)
    parsed = neon_resp["parsed"]
    raw_incidents = parsed.get("incidents") or []
    incident_ded, kept_incidents = deduplicate_incidents(
        raw_incidents, cand_dur, allowed_codes=ALLOWED_INCIDENT_CODES
    )
    dur_ded = duration_penalty(
        cand_dur,
        ref.duration_s - 0.5,
        ref.duration_s + 0.5,
        step_s=1.0,
        pts_per_step=2,
    )
    total_ded = incident_ded + dur_ded

    # Step 4: Weighted Perceptual Harmonic Coupling (80% VLM + 20% Programmatic) + Genuine-Freeze-Only Ceiling
    measured = meas["measured"]
    observed = max(0.0, 100.0 - float(total_ded))
    raw_score = (1.0 / (0.80 / observed + 0.20 / measured)) if (measured > 0 and observed > 0) else 0.0

    max_freeze_s = max((float(srow["still_while_moving_s"]) for srow in meas["scenes"]), default=0.0)
    freeze_scenes = [srow["id"] for srow in meas["scenes"] if float(srow["still_while_moving_s"]) >= FREEZE_SOFT_S]
    budget = 100.0
    if max_freeze_s >= FREEZE_HARSH_S:
        budget = FREEZE_CAP_HARSH
    elif max_freeze_s >= FREEZE_SOFT_S:
        budget = FREEZE_CAP_SOFT
    if raw_score <= budget:
        final_score = raw_score
    else:
        final_score = budget + (raw_score - budget) * (100.0 - budget) / 100.0
    score = round2(final_score)

    receipt = {
        "family": FAMILY,
        "task_id": task_id,
        "system": sys_id,
        "status": "scored",
        "rule_version": RULE_VERSION,
        "candidate_sha256": cand_sha,
        "reference_sha256": ref.ref_sha256,
        "video_path": str(cand_video),
        "duration_s": round(cand_dur, 3),
        "reference_duration_s": round(ref.duration_s, 3),
        "score": score,
        "gate": gate,
        "factors": {
            "visual_fidelity": meas["visual_fidelity"],
            "dynamic_fidelity": meas["dynamic_fidelity"],
            "measured": round2(measured),
            "incident_deduction": incident_ded,
            "duration_deduction": dur_ded,
            "total_deduction": total_ded,
            "observed": round2(observed),
            "raw_score": round2(raw_score),
            "max_freeze_s": max_freeze_s,
            "freeze_budget": budget,
            "freeze_capped": budget < 100.0,
            "freeze_scenes": freeze_scenes,
        },
        "measurements": {
            "bg_hex": ref.bg_hex,
            "mean_frame_mae": meas["mean_frame_mae"],
            "cand_motion_energy": meas["cand_motion_energy"],
            "scenes": meas["scenes"],
        },
        "neon_review": {
            "cache_key": neon_resp.get("cache_key"),
            "cached": neon_resp.get("cached"),
            "modelVersion": neon_resp.get("modelVersion"),
            "usageMetadata": neon_resp.get("usageMetadata"),
            "scene_checks": parsed.get("scene_checks") or [],
            "incidents": kept_incidents,
            "overall_summary": parsed.get("overall_summary") or "",
        },
        "elapsed_s": round(time.time() - t0, 2),
    }
    save_receipt(FAMILY, task_id, sys_id, receipt)
    return receipt


evaluate_candidate = evaluate_one


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def run_batch(
    candidates: list[dict[str, Any]],
    *,
    workers: int = 8,
    save_sheet_dir: Path | None = None,
    force: bool = False,
) -> list[dict[str, Any]]:
    """Evaluate candidates grouped by task so each reference bundle is built once and evicted cleanly."""
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in candidates:
        by_task[c["task_id"]].append(c)

    all_results: list[dict[str, Any]] = []
    t_start = time.time()

    for tid in sorted(by_task):
        tcands = by_task[tid]
        ready_cands = [c for c in tcands if c["status"] in ("ready", "terminal_zero")]
        if not ready_cands:
            continue
        # Pre-load reference bundle once on main thread if any ready candidate needs scoring
        need_ref = any(c["status"] == "ready" for c in ready_cands)
        if need_ref:
            get_reference_bundle(tid)

        with ThreadPoolExecutor(max_workers=min(workers, len(ready_cands))) as ex:
            futs = {
                ex.submit(evaluate_one, c, save_sheet_dir=save_sheet_dir, force=force): c
                for c in ready_cands
            }
            for fut in as_completed(futs):
                c = futs[fut]
                try:
                    res = fut.result()
                    all_results.append(res)
                    f = res.get("factors") or {}
                    cached_flag = (res.get("neon_review") or {}).get("cached")
                    print(
                        f"[{tid}] {c['system']:15s} -> score={res['score']:6.2f} "
                        f"| vis={f.get('visual_fidelity', 0):.3f} dyn={f.get('dynamic_fidelity', 0):.3f} "
                        f"meas={f.get('measured', 0):5.1f} ded={f.get('total_deduction', 0):3d} "
                        f"obs={f.get('observed', 0):5.1f} gate={res['gate']['passed']} "
                        f"cached={cached_flag} ({res.get('elapsed_s', 0):.1f}s)",
                        flush=True,
                    )
                except Exception as exc:
                    err_rec = {
                        "family": FAMILY,
                        "task_id": tid,
                        "system": c["system"],
                        "status": "error",
                        "rule_version": RULE_VERSION,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                    save_receipt(FAMILY, tid, c["system"], err_rec)
                    all_results.append(err_rec)
                    print(f"[{tid}] {c['system']:15s} -> ERROR: {type(exc).__name__}: {exc}", flush=True)

        evict_reference_bundle(tid)

    print(f"\nBatch finished: {len(all_results)} slots in {time.time() - t_start:.1f}s", flush=True)
    return all_results


def self_check_reference(task_id: str) -> None:
    """Sanity check: reference vs itself must score visual=1.0, dynamic=1.0, measured=100.0."""
    ref = get_reference_bundle(task_id)
    meas = measure_candidate(ref.ref_video, ref.fps, ref)
    print(
        f"[SELF-CHECK {task_id}] ref vs ref: vis={meas['visual_fidelity']:.6f}, "
        f"dyn={meas['dynamic_fidelity']:.6f}, meas={meas['measured']:.2f}, "
        f"scene_inks={[s['ink_difference'] for s in meas['scenes']]}"
    )
    assert meas["visual_fidelity"] > 0.999, f"Ref self-check vis failed: {meas['visual_fidelity']}"
    assert meas["dynamic_fidelity"] > 0.999, f"Ref self-check dyn failed: {meas['dynamic_fidelity']}"


def main() -> None:
    p = argparse.ArgumentParser(description="FrontierCutBench P04 Motion Graphics Replication Evaluator")
    p.add_argument("--mode", choices=["run", "summary", "selfcheck"], default="run")
    p.add_argument("--tasks", nargs="+", default=None, help="Optional subset of P04 task IDs")
    p.add_argument("--systems", nargs="+", default=None, help="Optional subset of system IDs")
    p.add_argument("--workers", type=int, default=6, help="Parallel worker threads per task")
    p.add_argument("--force", action="store_true", help="Re-evaluate even if cached receipt exists")
    args = p.parse_args()

    if args.mode == "selfcheck":
        tids = args.tasks or ["P04-0001"]
        for tid in tids:
            self_check_reference(tid)
        return

    if args.mode == "summary":
        summary = summarize_family(FAMILY, write_report=True)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    cands = collect_family_candidates(FAMILY, task_ids=args.tasks, systems=args.systems)
    ready = [c for c in cands if c["status"] in ("ready", "terminal_zero")]
    print(f"P04 full run: {len(ready)} ready/terminal slots out of {len(cands)} total slots", flush=True)
    run_batch(ready, workers=args.workers, save_sheet_dir=None, force=args.force)
    summary = summarize_family(FAMILY, write_report=True)
    print("\n=== P04 FAMILY SUMMARY ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
