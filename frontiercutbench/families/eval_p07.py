"""Unified P07 (L3 Multi-cam Directing) evaluation engine covering all 3 profiles:
  - meeting (8 tasks)
  - performance (4 tasks)
  - demonstration (3 tasks)

Evaluation architecture:
  - Programmatic audio matching (original_audio_fraction) at 8 kHz via normalized FFT cross-correlation.
  - Programmatic camera identification & time-local AV sync measurement (picture_minus_audio_s <= 0.12s)
    across thirds {1, 2, 3}, with aspect-crop views and SIFT+affine viewport fallback.
  - Programmatic speaker_visibility for meeting tasks from 5 Hz camera trace + speaker-clock.json + AMI meetings.xml.
  - Blinded Gemini 4 Neon audiovisual directing & event review (zero system/model name leakage).
  - Strict profile coupling formulas:
      meeting:
        100 * mean([mean(speaker_vis), min(handoff_crit, orientation), min(reaction_crit, interaction), continuity])
            * min(clock, sound) - ded
      performance / demonstration:
        100 * local_min * sqrt(mean(criteria) * sqrt(continuity * selection)) * min(clock, sound) - ded
"""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median
import subprocess
import sys
import threading
import time
from typing import Any
from xml.etree import ElementTree
from zipfile import ZipFile

import av
import cv2
import numpy as np
from scipy.signal import butter, correlate, sosfiltfilt

cv2.setNumThreads(1)

_EVAL_ROOT = Path(__file__).resolve().parents[1]
if str(_EVAL_ROOT) not in sys.path:
    sys.path.insert(0, str(_EVAL_ROOT))

from frontiercutbench.core.media_utils import (
    FFMPEG_BIN,
    encode_video_clip,
    ffprobe_info,
)
from frontiercutbench.core.neon_client import call_neon_json, inline_part, run_parallel, text_part
from frontiercutbench.core.paths import (
    CACHE_DIR,
    REF_ROOT,
    collect_family_candidates,
    get_family_tasks,
    get_task_packet_dir,
    load_contract,
    load_ref_contract,
    load_task_instruction,
    read_json,
    resolve_proof_path,
    sha256_file,
    write_json,
)
from frontiercutbench.core.scoring_base import (
    ANCHORS_5,
    ANCHORS_6,
    clamp01,
    deduplicate_incidents,
    duration_penalty,
    load_receipt,
    round2,
    save_receipt,
    summarize_family,
)

RULE_VERSION = "p07-neon-v3"
AUDIO_RATE = 8000
AUDIO_CORR_THRESHOLD = 0.70
AV_SYNC_TOLERANCE_S = 0.12
ALLOWED_L3_INCIDENT_CODES = {
    "render_gap",
    "export_overlay",
    "unrequested_audio",
    "duplicate_block",
}

SCENE_GUIDANCE = {
    "meeting": (
        "Meeting multi-cam directing focus: substantive speaker handoffs should clearly show both the speaker "
        "and the respondent; overlapping crosstalk may use an appropriate wide/establishing shot to clarify "
        "spatial relationships; reactions, eye contact, gestures, or shared objects should make the conversation "
        "legible. Single-camera lock-in (staying on a single close-up or single wide angle for all or nearly all "
        "of the program) severely degrades visual coverage and must NOT receive a high score."
    ),
    "performance": (
        "Performance multi-cam directing focus: verify hand/instrument technique, musical phrasing progression, "
        "and emotional/expressive interplay. Motivated holds and multiple valid angle choices are acceptable — "
        "do not judge by mechanical cut count alone; however, prolonged lock-in on an uninformative or obstructed "
        "angle, missing key phrases or hand details, noticeable A/V desync, or jarring premature cuts must be "
        "strictly penalized."
    ),
    "demonstration": (
        "Demonstration/instructional multi-cam directing focus: verify setup clarity, hand/tool action visibility, "
        "and visible result state. Shots must clearly establish the target object, action execution, and state "
        "change while keeping original audio aligned with each step; obstructing hands/tools/results or cutting "
        "to irrelevant angles must be strictly penalized."
    ),
}

_ATLAS_LOCKS: dict[str, threading.Lock] = {}
_ATLAS_LOCKS_GUARD = threading.Lock()
_ATLAS_MEM_CACHE: dict[str, dict[str, Any]] = {}
_AMI_MAP_CACHE: dict[str, dict[str, str]] | None = None


def _get_atlas_lock(task_id: str) -> threading.Lock:
    with _ATLAS_LOCKS_GUARD:
        if task_id not in _ATLAS_LOCKS:
            _ATLAS_LOCKS[task_id] = threading.Lock()
        return _ATLAS_LOCKS[task_id]


def load_ami_speaker_camera_map() -> dict[str, dict[str, str]]:
    """Load exact speaker_id (A/B/C/D) -> camera (closeup1..4) mapping from AMI meetings.xml."""
    global _AMI_MAP_CACHE
    if _AMI_MAP_CACHE is not None:
        return _AMI_MAP_CACHE
    ami_zip = REF_ROOT / "p07/ami_public_manual_1.6.2.zip"
    if not ami_zip.is_file():
        raise FileNotFoundError(f"Missing AMI annotation archive: {ami_zip}")
    with ZipFile(ami_zip) as zf:
        mpaths = [n for n in zf.namelist() if n.endswith("corpusResources/meetings.xml")]
        if len(mpaths) != 1:
            raise RuntimeError(f"Expected 1 meetings.xml in {ami_zip}, found {len(mpaths)}")
        root = ElementTree.fromstring(zf.read(mpaths[0]))
        mapping: dict[str, dict[str, str]] = {}
        for m in root:
            obs = m.get("observation")
            if not obs:
                continue
            sp_map = {}
            for s in m.findall("speaker"):
                agent = s.attrib.get("nxt_agent")
                cam = s.attrib.get("camera", "").lower()
                if agent and cam:
                    sp_map[agent] = cam
            if sp_map:
                mapping[obs] = sp_map
    _AMI_MAP_CACHE = mapping
    return mapping


# ---------------------------------------------------------------------------
# Fast audio & frame helpers
# ---------------------------------------------------------------------------

def extract_mono_pcm(path: str | Path, sr: int = AUDIO_RATE) -> np.ndarray:
    """Decode mono float64 PCM at sr Hz using ffmpeg; empty array if no audio."""
    cmd = [
        FFMPEG_BIN, "-nostdin", "-v", "error",
        "-i", str(path),
        "-vn", "-ac", "1", "-ar", str(sr),
        "-f", "f32le", "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0 or not proc.stdout:
        return np.zeros(0, dtype=np.float64)
    return np.frombuffer(proc.stdout, dtype="<f4").astype(np.float64)


def locate_audio_needle(haystack: np.ndarray, needle: np.ndarray, sr: int = AUDIO_RATE) -> tuple[float, float] | None:
    """Normalized FFT cross-correlation peak (offset_s_in_haystack, corr)."""
    n = len(needle)
    if n < sr // 10 or len(haystack) < n:
        return None
    nd = needle - needle.mean()
    nd_energy = float(np.dot(nd, nd))
    if nd_energy < 1e-10:
        return None
    sums = np.concatenate(([0.0], np.cumsum(haystack, dtype=np.float64)))
    sq = np.concatenate(([0.0], np.cumsum(haystack * haystack, dtype=np.float64)))
    power = sq[n:] - sq[:-n] - ((sums[n:] - sums[:-n]) ** 2) / n
    corr_raw = correlate(haystack, nd, mode="valid", method="fft")
    denom = np.sqrt(np.maximum(power * nd_energy, 1e-18))
    scores = corr_raw / denom
    idx = int(np.argmax(scores))
    return idx / float(sr), float(scores[idx])


def decode_coarse_and_fine_pyav(
    path: str | Path,
    coarse_fps: float,
    fine_centers: list[float],
    half_window_s: float = 0.65,
    width: int = 80,
    height: int = 45,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Single-pass sequential PyAV decode extracting both coarse grid frames and fine-window frames.

    Returns (coarse_times, coarse_frames_u8, fine_times, fine_frames_u8).
    """
    # Build sorted merged fine intervals
    intervals: list[tuple[float, float]] = []
    for c in sorted(fine_centers):
        lo, hi = max(0.0, c - half_window_s), c + half_window_s
        if intervals and lo <= intervals[-1][1] + 0.05:
            intervals[-1] = (intervals[-1][0], max(intervals[-1][1], hi))
        else:
            intervals.append((lo, hi))

    coarse_step = 1.0 / coarse_fps
    next_coarse_t = 0.0
    iv_idx = 0
    n_iv = len(intervals)

    coarse_times: list[float] = []
    coarse_frames: list[np.ndarray] = []
    fine_times: list[float] = []
    fine_frames: list[np.ndarray] = []

    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        stream.thread_count = 4
        tb = float(stream.time_base)
        for frame in container.decode(stream):
            if frame.pts is None:
                continue
            t = float(frame.pts * tb)
            if t < 0.0:
                continue

            want_coarse = t + 1e-4 >= next_coarse_t
            while iv_idx < n_iv and t > intervals[iv_idx][1] + 0.02:
                iv_idx += 1
            want_fine = (iv_idx < n_iv) and (intervals[iv_idx][0] - 0.02 <= t <= intervals[iv_idx][1] + 0.02)

            if not want_coarse and not want_fine:
                continue

            if frame.format.name.startswith(("yuv", "nv12", "gray")):
                plane = frame.planes[0]
                y = np.frombuffer(plane, dtype=np.uint8).reshape(frame.height, plane.line_size)[:, : frame.width]
            else:
                y = frame.to_ndarray(format="gray")
            arr = cv2.resize(y, (width, height), interpolation=cv2.INTER_AREA)

            if want_coarse:
                # Fill any skipped slots if frame step > coarse_step
                while next_coarse_t <= t + 1e-4:
                    coarse_times.append(round(next_coarse_t, 4))
                    coarse_frames.append(arr)
                    next_coarse_t += coarse_step

            if want_fine:
                if not fine_times or t - fine_times[-1] > 0.005:
                    fine_times.append(t)
                    fine_frames.append(arr)

    ct_arr = np.asarray(coarse_times, dtype=np.float64)
    cf_arr = np.stack(coarse_frames, axis=0) if coarse_frames else np.zeros((0, height, width), dtype=np.uint8)
    ft_arr = np.asarray(fine_times, dtype=np.float64)
    ff_arr = np.stack(fine_frames, axis=0) if fine_frames else np.zeros((0, height, width), dtype=np.uint8)
    return ct_arr, cf_arr, ft_arr, ff_arr


def detect_active_x_bounds(frames_u8: np.ndarray) -> tuple[int, int]:
    """Detect non-black horizontal active bounds [x0, x1) on grayscale/Y-plane (N, H, W) frames.

    Handles both full-range (black=0) and limited-range YUV Y-plane (black=16) pillarboxes.
    """
    if len(frames_u8) == 0:
        return 0, 80
    sample = frames_u8[:: max(1, len(frames_u8) // 25)].astype(np.float32)
    col_mean = sample.mean(axis=(0, 1))
    col_std = sample.std(axis=(0, 1))
    w = frames_u8.shape[2]
    floor = float(col_mean.min())
    active = np.where((col_mean > floor + 8.0) & (col_std > 3.5))[0]
    if len(active) < w // 4:
        return 0, w
    x0 = max(0, int(active[0]))
    x1 = min(w, int(active[-1]) + 1)
    # Trim 1px border bleed on pillarbox edge
    if x0 > 2:
        x0 = min(x1 - 4, x0 + 1)
    if x1 < w - 2:
        x1 = max(x0 + 4, x1 - 1)
    return x0, x1


def _norm_resize_batch(crops: np.ndarray, out_w: int = 32, out_h: int = 18) -> np.ndarray:
    """Resize (N, h, w) uint8 crops to (N, out_h*out_w) zero-mean unit-norm float32."""
    n = len(crops)
    if n == 0:
        return np.zeros((0, out_h * out_w), dtype=np.float32)
    out = np.empty((n, out_h * out_w), dtype=np.float32)
    for i in range(n):
        v = cv2.resize(crops[i], (out_w, out_h), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
        v -= v.mean()
        out[i] = v / max(1e-6, float(np.linalg.norm(v)))
    return out


def compute_source_views(frames_u8: np.ndarray, x0: int, x1: int) -> dict[str, np.ndarray]:
    """Compute 4 geometric views of source frames to match direct, blurred-pillar, and 16:9 aspect-fill crops."""
    if len(frames_u8) == 0:
        empty = np.zeros((0, 32 * 18), dtype=np.float32)
        return {"full": empty, "active": empty, "fill_mid": empty, "fill_top": empty}
    _, h, w = frames_u8.shape
    w_act = max(4, x1 - x0)
    # Height of a 16:9 crop inside the active pillarbox width
    h_fill = max(4, min(h, int(round(w_act * 9.0 / 16.0))))
    ym0 = max(0, (h - h_fill) // 2)
    ym1 = min(h, ym0 + h_fill)
    yt0 = max(0, min(h - h_fill, int(round(h * 0.35 - h_fill / 2.0))))
    yt1 = min(h, yt0 + h_fill)
    return {
        "full": _norm_resize_batch(frames_u8),
        "active": _norm_resize_batch(frames_u8[:, :, x0:x1]),
        "fill_mid": _norm_resize_batch(frames_u8[:, ym0:ym1, x0:x1]),
        "fill_top": _norm_resize_batch(frames_u8[:, yt0:yt1, x0:x1]),
    }


def compute_candidate_views(frames_u8: np.ndarray, x_bounds_set: set[tuple[int, int]]) -> dict[str, np.ndarray]:
    """Compute full view, source-matched active views, and standard 4:3 / 5:4 centered pillarbox views."""
    views: dict[str, np.ndarray] = {"full": _norm_resize_batch(frames_u8)}
    if len(frames_u8) > 0:
        w = frames_u8.shape[2]
        # 4:3 centered in 16:9 -> [12.5%, 87.5%]; 5:4 (AMI 352x288) centered in 16:9 -> [15.6%, 84.4%]
        for tag, frac in (("pillar_43", 0.125), ("pillar_54", 0.15625)):
            px0 = max(0, int(round(w * frac)))
            px1 = min(w, w - px0)
            views[tag] = _norm_resize_batch(frames_u8[:, :, px0:px1])
    else:
        empty = np.zeros((0, 32 * 18), dtype=np.float32)
        views["pillar_43"] = empty
        views["pillar_54"] = empty
    for x0, x1 in sorted(x_bounds_set):
        views[f"act_{x0}_{x1}"] = _norm_resize_batch(frames_u8[:, :, x0:x1])
    return views


def choose_av_sample_centers(contract: dict[str, Any], source_dur: float) -> list[float]:
    """Choose ~28-36 timestamps covering all 3 thirds + all event midpoints."""
    pts: list[float] = []
    # 9 evenly spaced points per third (27 total) staying away from boundary
    for third in range(3):
        lo = third * (source_dur / 3.0) + (2.5 if third == 0 else 1.5)
        hi = (third + 1) * (source_dur / 3.0) - (2.5 if third == 2 else 1.5)
        if hi > lo:
            for x in np.linspace(lo, hi, 9):
                pts.append(round(float(x), 3))
    for ev in contract.get("events", []):
        mid = 0.5 * (float(ev["start_s"]) + float(ev["end_s"]))
        if 2.0 <= mid <= source_dur - 2.0:
            pts.append(round(mid, 3))
    pts.sort()
    dedup: list[float] = []
    for p in pts:
        if not dedup or p - dedup[-1] >= 1.5:
            dedup.append(p)
    return dedup


# ---------------------------------------------------------------------------
# Task Source Atlas (cached per task_id)
# ---------------------------------------------------------------------------

def load_task_atlas(task_id: str) -> dict[str, Any]:
    """Load or build the source audio + coarse/fine camera descriptor atlas for task_id."""
    if task_id in _ATLAS_MEM_CACHE:
        return _ATLAS_MEM_CACHE[task_id]

    lock = _get_atlas_lock(task_id)
    with lock:
        if task_id in _ATLAS_MEM_CACHE:
            return _ATLAS_MEM_CACHE[task_id]

        contract = load_contract(task_id)
        ref_contract = load_ref_contract(task_id)
        profile = contract["rubric_profile"]
        pkt = get_task_packet_dir(task_id)
        dsw = read_json(resolve_proof_path(ref_contract, "director_source_windows"))
        source_dur = float(dsw["duration_s"])
        program_wav = pkt / "Input/program.wav"
        cam_paths = sorted((pkt / "Input/cameras").glob("*.mp4"))
        cam_names = [p.stem for p in cam_paths]
        coarse_fps = 5.0 if profile == "meeting" else 2.0
        av_centers = choose_av_sample_centers(contract, source_dur)

        atlas_dir = CACHE_DIR / "p07_atlas"
        atlas_dir.mkdir(parents=True, exist_ok=True)
        cache_npz = atlas_dir / f"{task_id}_{RULE_VERSION}.npz"
        cache_meta = atlas_dir / f"{task_id}_{RULE_VERSION}.json"

        ref_audio = extract_mono_pcm(program_wav, sr=AUDIO_RATE)

        if cache_npz.is_file() and cache_meta.is_file():
            meta = read_json(cache_meta)
            if meta.get("cam_names") == cam_names and meta.get("coarse_fps") == coarse_fps:
                data = np.load(cache_npz)
                cam_xbounds = {c: tuple(meta["cam_xbounds"][c]) for c in cam_names}
                coarse_views = {
                    c: {vk: data[f"cv_{c}_{vk}"] for vk in ("full", "active", "fill_mid", "fill_top")}
                    for c in cam_names
                }
                fine_times = {c: data[f"ft_{c}"] for c in cam_names}
                fine_views = {
                    c: {vk: data[f"fv_{c}_{vk}"] for vk in ("full", "active", "fill_mid", "fill_top")}
                    for c in cam_names
                }
                atlas = {
                    "task_id": task_id,
                    "profile": profile,
                    "source_dur": source_dur,
                    "cam_names": cam_names,
                    "cam_paths": {p.stem: str(p) for p in cam_paths},
                    "cam_xbounds": cam_xbounds,
                    "program_wav": str(program_wav),
                    "ref_audio": ref_audio,
                    "coarse_fps": coarse_fps,
                    "coarse_views": coarse_views,
                    "av_centers": meta["av_centers"],
                    "fine_times": fine_times,
                    "fine_views": fine_views,
                }
                _ATLAS_MEM_CACHE[task_id] = atlas
                return atlas

        cam_xbounds: dict[str, tuple[int, int]] = {}
        coarse_views: dict[str, dict[str, np.ndarray]] = {}
        fine_times: dict[str, np.ndarray] = {}
        fine_views: dict[str, dict[str, np.ndarray]] = {}
        arrays_to_save: dict[str, np.ndarray] = {}

        def _decode_cam(p: Path):
            _, c_frames, ft, f_frames = decode_coarse_and_fine_pyav(
                p, coarse_fps=coarse_fps, fine_centers=av_centers, half_window_s=0.70
            )
            x0, x1 = detect_active_x_bounds(c_frames)
            cv_dict = compute_source_views(c_frames, x0, x1)
            fv_dict = compute_source_views(f_frames, x0, x1)
            return p.stem, (x0, x1), cv_dict, ft, fv_dict

        with ThreadPoolExecutor(max_workers=min(8, len(cam_paths))) as ex:
            for cname, xb, cv_dict, ft, fv_dict in ex.map(_decode_cam, cam_paths):
                cam_xbounds[cname] = xb
                coarse_views[cname] = {k: v.astype(np.float16) for k, v in cv_dict.items()}
                fine_times[cname] = ft
                fine_views[cname] = {k: v.astype(np.float16) for k, v in fv_dict.items()}
                arrays_to_save[f"ft_{cname}"] = ft
                for vk in ("full", "active", "fill_mid", "fill_top"):
                    arrays_to_save[f"cv_{cname}_{vk}"] = cv_dict[vk].astype(np.float16)
                    arrays_to_save[f"fv_{cname}_{vk}"] = fv_dict[vk].astype(np.float16)

        tmp_npz = cache_npz.with_suffix(".tmp.npz")
        np.savez(tmp_npz, **arrays_to_save)
        tmp_npz.replace(cache_npz)
        write_json(cache_meta, {
            "task_id": task_id,
            "rule_version": RULE_VERSION,
            "profile": profile,
            "source_dur": source_dur,
            "cam_names": cam_names,
            "cam_xbounds": {c: list(v) for c, v in cam_xbounds.items()},
            "coarse_fps": coarse_fps,
            "av_centers": av_centers,
        })

        atlas = {
            "task_id": task_id,
            "profile": profile,
            "source_dur": source_dur,
            "cam_names": cam_names,
            "cam_paths": {p.stem: str(p) for p in cam_paths},
            "cam_xbounds": cam_xbounds,
            "program_wav": str(program_wav),
            "ref_audio": ref_audio,
            "coarse_fps": coarse_fps,
            "coarse_views": coarse_views,
            "av_centers": av_centers,
            "fine_times": fine_times,
            "fine_views": fine_views,
        }
        _ATLAS_MEM_CACHE[task_id] = atlas
        return atlas


# ---------------------------------------------------------------------------
# Programmatic Audio, Camera Trace, Speaker Visibility & AV Sync Measurement
# ---------------------------------------------------------------------------

def measure_audio_alignment(
    ref_audio: np.ndarray,
    cand_audio: np.ndarray,
    source_dur: float,
) -> dict[str, Any]:
    """Slide 67 1.1s windows across source audio and locate in candidate audio (±3.0s)."""
    n_win = round(1.1 * AUDIO_RATE)  # 8800
    search_pad = round(3.0 * AUDIO_RATE)  # ±3.0s
    centers = np.linspace(2.0, max(2.5, source_dur - 2.0), 67)

    windows: list[dict[str, Any]] = []
    active_count = 0
    matched_count = 0
    for c in centers:
        left = float(c) - 0.55
        a = round(left * AUDIO_RATE)
        b = a + n_win
        if a < 0 or b > len(ref_audio):
            continue
        needle = ref_audio[a:b]
        if float(np.std(needle)) < 1e-4:
            windows.append({
                "source_s": round(float(c), 3),
                "silent_source": True,
                "correlation": None,
                "candidate_minus_source_s": None,
            })
            continue
        active_count += 1
        h_start = max(0, a - search_pad)
        h_end = min(len(cand_audio), b + search_pad)
        res = locate_audio_needle(cand_audio[h_start:h_end], needle) if h_end - h_start >= n_win else None
        if res is not None:
            pos_in_h, corr = res
            cand_left = h_start / float(AUDIO_RATE) + pos_in_h
            offset = cand_left - left
        else:
            corr = 0.0
            offset = None
        ok = (offset is not None) and (corr >= AUDIO_CORR_THRESHOLD)
        if ok:
            matched_count += 1
        windows.append({
            "source_s": round(float(c), 3),
            "silent_source": False,
            "correlation": round(float(corr), 5),
            "candidate_minus_source_s": round(float(offset), 5) if ok else None,
        })

    orig_frac = (matched_count / active_count) if active_count > 0 else 0.0

    # Diagnostic highpass check (150Hz) when fullband match is < 0.90 (provenance info only)
    hp_frac = None
    if orig_frac < 0.90 and len(cand_audio) >= AUDIO_RATE * 2 and len(ref_audio) >= AUDIO_RATE * 2:
        try:
            sos = butter(5, 150, btype="highpass", fs=AUDIO_RATE, output="sos")
            ref_hp = sosfiltfilt(sos, ref_audio)
            cand_hp = sosfiltfilt(sos, cand_audio)
            hp_ok = 0
            for w in windows:
                if w.get("silent_source"):
                    continue
                left = w["source_s"] - 0.55
                a = round(left * AUDIO_RATE)
                b = a + n_win
                h_start = max(0, a - search_pad)
                h_end = min(len(cand_hp), b + search_pad)
                res = locate_audio_needle(cand_hp[h_start:h_end], ref_hp[a:b]) if h_end - h_start >= n_win else None
                if res is not None and res[1] >= AUDIO_CORR_THRESHOLD:
                    hp_ok += 1
            hp_frac = round(hp_ok / max(1, active_count), 4)
        except Exception:
            hp_frac = None

    return {
        "original_audio_fraction": round(float(orig_frac), 5),
        "active_windows": active_count,
        "matched_windows": matched_count,
        "highpass_150hz_diagnostic_fraction": hp_frac,
        "sound_windows": windows,
    }


def match_camera_trace(
    cand_frames: np.ndarray,
    atlas: dict[str, Any],
) -> tuple[list[str], dict[str, Any]]:
    """Identify active camera at coarse_fps across candidate timeline (supports pillarbox, blur-fill, 16:9 crop-fill)."""
    fps = atlas["coarse_fps"]
    cam_names = atlas["cam_names"]
    n_cand = len(cand_frames)
    if n_cand == 0:
        return [], {"sample_count": 0, "camera_distribution": {}, "camera_switch_count": 0, "unique_cameras_used": 0}

    xbounds_set = set(atlas["cam_xbounds"].values())
    cviews = compute_candidate_views(cand_frames, xbounds_set)
    c_full = cviews["full"]

    n_cams = len(cam_names)
    best_sims = np.full((n_cand, n_cams), -1.0, dtype=np.float32)

    for ci, cname in enumerate(cam_names):
        sviews = atlas["coarse_views"][cname]
        x0, x1 = atlas["cam_xbounds"][cname]
        c_act = cviews[f"act_{x0}_{x1}"]
        s_full = sviews["full"].astype(np.float32)
        s_act = sviews["active"].astype(np.float32)
        s_fmid = sviews["fill_mid"].astype(np.float32)
        s_ftop = sviews["fill_top"].astype(np.float32)
        n_src = len(s_full)
        if n_src == 0:
            continue
        limit = min(n_cand, n_src)
        best_c = np.full(limit, -1.0, dtype=np.float32)
        # View pairs covering: direct copy, blurred-pillar fill (source/4:3/5:4), 16:9 stretch, 16:9 crop-fill
        pairs = (
            (c_full, s_full),
            (c_act, s_act),
            (cviews["pillar_43"], s_act),
            (cviews["pillar_54"], s_act),
            (c_full, s_act),
            (c_full, s_fmid),
            (c_full, s_ftop),
        )
        for shift in (-1, 0, 1):
            c_lo = max(0, -shift)
            c_hi = min(limit, n_src - shift)
            if c_hi <= c_lo:
                continue
            s_lo = c_lo + shift
            s_hi = c_hi + shift
            for cv_arr, sv_arr in pairs:
                sim = np.sum(cv_arr[c_lo:c_hi] * sv_arr[s_lo:s_hi], axis=1)
                best_c[c_lo:c_hi] = np.maximum(best_c[c_lo:c_hi], sim)
        best_sims[:limit, ci] = best_c

    order = np.argsort(best_sims, axis=1)
    top_idx = order[:, -1]
    top_val = best_sims[np.arange(n_cand), top_idx]
    sec_val = best_sims[np.arange(n_cand), order[:, -2]] if n_cams >= 2 else np.full(n_cand, -1.0)

    trace: list[str] = []
    for i in range(n_cand):
        t_v, s_v = float(top_val[i]), float(sec_val[i])
        if (t_v >= 0.84 and (t_v - s_v) >= 0.08) or (t_v >= 0.92 and (1.0 - t_v) <= 0.30 * max(1e-6, 1.0 - s_v)):
            trace.append(cam_names[int(top_idx[i])])
        else:
            trace.append("unknown")

    # Debounce single-frame flicker when counting switches
    smoothed = trace.copy()
    for i in range(1, len(smoothed) - 1):
        if smoothed[i] != smoothed[i - 1] and smoothed[i - 1] == smoothed[i + 1]:
            smoothed[i] = smoothed[i - 1]

    switches = 0
    prev_real = None
    for cam in smoothed:
        if cam == "unknown":
            continue
        if prev_real is not None and cam != prev_real:
            switches += 1
        prev_real = cam

    counts = Counter(trace)
    dist = {k: round(v / n_cand, 4) for k, v in sorted(counts.items())}
    unique_used = sum(1 for k, v in counts.items() if k != "unknown" and v / n_cand >= 0.02)

    stats = {
        "sample_fps": fps,
        "sample_count": n_cand,
        "camera_distribution": dist,
        "camera_switch_count": switches,
        "unique_cameras_used": unique_used,
        "unknown_fraction": round(counts.get("unknown", 0) / n_cand, 4),
    }
    return trace, stats


def compute_meeting_speaker_visibility(
    task_id: str,
    trace: list[str],
    coarse_fps: float,
    source_dur: float,
) -> dict[str, Any]:
    """Compute programmatic speaker_visibility per speaker from 5 Hz camera trace + speaker-clock.json + AMI map."""
    contract = load_contract(task_id)
    ref_contract = load_ref_contract(task_id)
    sc = read_json(resolve_proof_path(ref_contract, "official_speaker_timing"))
    obs = sc["source"]
    ami_map = load_ami_speaker_camera_map().get(obs)
    if not ami_map:
        raise ValueError(f"Missing AMI speaker-to-camera mapping for {task_id} ({obs})")

    speaker_ids: list[str] = contract["speaker_ids"]
    turns = sc["turns"]
    n_source = int(round(source_dur * coarse_fps))
    pts = np.arange(n_source, dtype=np.float64) / coarse_fps

    active = {sp: np.zeros(n_source, dtype=bool) for sp in speaker_ids}
    for row in turns:
        sp = row["speaker"]
        if sp in active:
            active[sp] |= (float(row["start_s"]) <= pts) & (pts < float(row["end_s"]))
    total_active = np.sum(list(active.values()), axis=0)

    visibility: dict[str, float] = {}
    details: dict[str, dict[str, Any]] = {}
    for sp in speaker_ids:
        sp_cam = ami_map.get(sp, "")
        solo_idx = np.flatnonzero(active[sp] & (total_active == 1))
        used_overlap_fallback = False
        if len(solo_idx) == 0:
            solo_idx = np.flatnonzero(active[sp])
            used_overlap_fallback = True
        if len(solo_idx) == 0:
            visibility[sp] = 0.0
            details[sp] = {"camera": sp_cam, "samples": 0, "visible": 0, "overlap_fallback": True}
            continue
        vis = 0
        by_type = Counter()
        for idx in solo_idx:
            if idx >= len(trace):
                by_type["truncated"] += 1
                continue
            cam = trace[int(idx)]
            if cam == sp_cam:
                vis += 1
                by_type["speaker_closeup"] += 1
            elif cam == "corner":
                vis += 1
                by_type["corner"] += 1
            elif cam == "unknown":
                by_type["unknown"] += 1
            else:
                by_type["other_closeup"] += 1
        rate = vis / len(solo_idx)
        visibility[sp] = round(float(rate), 5)
        details[sp] = {
            "camera": sp_cam,
            "samples": int(len(solo_idx)),
            "visible": int(vis),
            "overlap_fallback": used_overlap_fallback,
            "breakdown": dict(by_type),
        }

    return {
        "ami_observation": obs,
        "speaker_camera_map": {sp: ami_map.get(sp) for sp in speaker_ids},
        "visibility": visibility,
        "mean_visibility": round(float(mean(visibility.values())), 5) if visibility else 0.0,
        "details": details,
    }


def _sift_viewport_fallback(
    cand_path: str | Path,
    atlas: dict[str, Any],
    sound_windows: list[dict[str, Any]],
    missing_thirds: set[int],
    cand_dur: float,
) -> list[dict[str, Any]]:
    """SIFT + affine viewport registration fallback for heavily cropped/zoomed candidates."""
    cv2.setNumThreads(1)
    sift = cv2.SIFT_create(nfeatures=400, contrastThreshold=0.018)
    bf = cv2.BFMatcher()
    shape = (480, 270)
    offsets = np.array([-0.40, -0.30, -0.22, -0.15, -0.08, 0.0, 0.08, 0.15, 0.22, 0.30, 0.40])
    source_dur = atlas["source_dur"]
    matched_sound = [w for w in sound_windows if w.get("candidate_minus_source_s") is not None]
    if not matched_sound:
        return []

    target_times = [
        t for t in atlas["av_centers"]
        if min(3, 1 + int(3 * t / source_dur)) in missing_thirds
        and t + 0.5 < min(source_dur, cand_dur)
    ]
    if not target_times:
        return []

    def _read_gray(cap: cv2.VideoCapture, t: float) -> np.ndarray | None:
        cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, t) * 1000.0)
        ok, frame = cap.read()
        if not ok or frame is None:
            return None
        return cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), shape, interpolation=cv2.INTER_AREA)

    def _affine(ref_kp_desc, tgt_kp_desc):
        k1, d1 = ref_kp_desc
        k2, d2 = tgt_kp_desc
        if d1 is None or d2 is None or len(k1) < 12 or len(k2) < 12:
            return None, 0
        matches = bf.knnMatch(d1, d2, k=2)
        good = [m for row in matches if len(row) == 2 for m, n in [row] if m.distance < 0.77 * n.distance]
        if len(good) < 12:
            return None, 0
        a = np.float32([k1[r.queryIdx].pt for r in good])
        b = np.float32([k2[r.trainIdx].pt for r in good])
        mat, inliers = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=2.5)
        if mat is None or inliers is None:
            return None, 0
        cnt = int(inliers.sum())
        if not (cnt >= 12 and cnt >= len(good) * 0.55 and 0.40 <= mat[0, 0] <= 4.0 and abs(mat[1, 0]) < 0.08 * mat[0, 0]):
            return None, 0
        return mat, cnt

    caps = {k: cv2.VideoCapture(p, cv2.CAP_FFMPEG) for k, p in atlas["cam_paths"].items()}
    cand_cap = cv2.VideoCapture(str(cand_path), cv2.CAP_FFMPEG)
    rows: list[dict[str, Any]] = []
    try:
        for t in target_times:
            dst = _read_gray(cand_cap, t)
            if dst is None:
                continue
            tgt_kd = sift.detectAndCompute(dst, None)
            options = []
            for cname, cap in caps.items():
                src_f = _read_gray(cap, t)
                if src_f is None:
                    continue
                mat, cnt = _affine(sift.detectAndCompute(src_f, None), tgt_kd)
                if mat is not None:
                    options.append((cnt, cname, mat))
            if not options:
                continue
            options.sort(key=lambda x: x[0], reverse=True)
            cnt, best_cam, mat = options[0]
            if len(options) > 1 and cnt < options[1][0] * 1.25:
                continue
            src_seq = []
            ok_all = True
            for o in offsets:
                fr = _read_gray(caps[best_cam], t + float(o))
                if fr is None:
                    ok_all = False
                    break
                src_seq.append(cv2.warpAffine(fr, mat, shape).astype(np.int16))
            if not ok_all:
                continue
            stack = np.stack(src_seq, axis=0)
            overlap = cv2.warpAffine(np.full((shape[1], shape[0]), 255, dtype=np.uint8), mat, shape) > 250
            moving = ((stack.max(axis=0) - stack.min(axis=0)) > 12) & overlap
            if int(np.count_nonzero(moving)) < 120:
                continue
            err = np.abs(stack[:, moving] - dst[moving]).mean(axis=1)
            best_i = int(err.argmin())
            lowest = float(err[best_i])
            if lowest > 24.0 or abs(offsets[best_i]) > 0.34:
                continue
            disjoint = np.abs(offsets - offsets[best_i]) >= 0.18
            if float(err[disjoint].min()) - lowest < max(0.35, lowest * 0.05):
                continue
            nearby = min(matched_sound, key=lambda w: abs(w["source_s"] - t))
            if abs(nearby["source_s"] - t) > max(2.5, source_dur / 35.0):
                continue
            video_delta = float(offsets[best_i])
            audio_offset = float(nearby["candidate_minus_source_s"])
            rows.append({
                "third": min(3, 1 + int(3 * t / source_dur)),
                "camera": best_cam,
                "candidate_s": round(t, 4),
                "source_s": round(t + video_delta, 4),
                "audio_offset_s": round(audio_offset, 5),
                "offset_s": round(video_delta + audio_offset, 5),
                "method": "sift_viewport",
            })
    finally:
        cand_cap.release()
        for cap in caps.values():
            cap.release()
    return rows


def measure_av_sync(
    cand_path: str | Path,
    cand_t: np.ndarray,
    cand_frames: np.ndarray,
    atlas: dict[str, Any],
    sound_windows: list[dict[str, Any]],
    cand_dur: float,
) -> dict[str, Any]:
    """Measure time-local picture_minus_audio_s across thirds using 5-frame motion subsequence matching."""
    source_dur = atlas["source_dur"]
    cam_names = atlas["cam_names"]
    matched_sound = [w for w in sound_windows if w.get("candidate_minus_source_s") is not None]
    if not matched_sound:
        return {
            "av_observations": [],
            "observed_thirds": [],
            "av_sync_pass_rate": 0.0,
            "median_offset_s": None,
            "max_abs_offset_s": None,
        }

    valid_centers = [t for t in atlas["av_centers"] if t + 0.55 < min(source_dur, cand_dur)]
    if not valid_centers or len(cand_t) < 5:
        return {
            "av_observations": [],
            "observed_thirds": [],
            "av_sync_pass_rate": 0.0,
            "median_offset_s": None,
            "max_abs_offset_s": None,
        }

    xbounds_set = set(atlas["cam_xbounds"].values())
    cviews = compute_candidate_views(cand_frames, xbounds_set)
    c_full_all = cviews["full"]

    rel_offsets = np.array([-0.20, -0.10, 0.0, 0.10, 0.20], dtype=np.float64)
    rows: list[dict[str, Any]] = []

    for center in valid_centers:
        c_indices = []
        ok_subseq = True
        for ro in rel_offsets:
            target_t = center + float(ro)
            j = int(np.argmin(np.abs(cand_t - target_t)))
            if abs(float(cand_t[j]) - target_t) > 0.055:
                ok_subseq = False
                break
            c_indices.append(j)
        if not ok_subseq:
            continue

        cf_sub = c_full_all[c_indices]
        ct_sub = cand_t[c_indices]
        mid_t = float(ct_sub[2])
        # Reject frozen/static 5-frame blocks
        c_motion = float(np.mean(1.0 - np.sum(cf_sub[:-1] * cf_sub[1:], axis=1)))
        if c_motion < 1e-5:
            continue

        # Score each source camera across all 5 geometric view pairs using vectorized matrix multiply
        cam_results = []
        for cname in cam_names:
            st = atlas["fine_times"][cname]
            if len(st) < 5:
                continue
            s_win_mask = np.abs(st - mid_t) <= 0.75
            s_win_idx = np.flatnonzero(s_win_mask)
            if len(s_win_idx) < 7:
                continue
            st_win = st[s_win_idx]
            anchor_mask = np.abs(st_win - mid_t) <= 0.52
            anchor_local = np.flatnonzero(anchor_mask)
            if len(anchor_local) < 5:
                continue

            # Map each anchor to its 5 corresponding local indices in st_win
            rel_dt = ct_sub - mid_t  # (5,)
            want_t = st_win[anchor_local][:, None] + rel_dt[None, :]  # (M, 5)
            # Vectorized nearest-frame lookup in st_win
            pos = np.searchsorted(st_win, want_t)
            pos = np.clip(pos, 0, len(st_win) - 1)
            pos_prev = np.maximum(0, pos - 1)
            use_prev = np.abs(st_win[pos_prev] - want_t) < np.abs(st_win[pos] - want_t)
            idx_5 = np.where(use_prev, pos_prev, pos)  # (M, 5)
            valid_anchors = np.all(np.abs(st_win[idx_5] - want_t) <= 0.05, axis=1)
            if not np.any(valid_anchors):
                continue
            idx_5 = idx_5[valid_anchors]
            shifts_s = st_win[anchor_local[valid_anchors]] - mid_t  # (M',)

            x0, x1 = atlas["cam_xbounds"][cname]
            ca_sub = cviews[f"act_{x0}_{x1}"][c_indices]
            sv = atlas["fine_views"][cname]
            view_pairs = (
                (cf_sub, sv["full"][s_win_idx].astype(np.float32)),
                (ca_sub, sv["active"][s_win_idx].astype(np.float32)),
                (cf_sub, sv["active"][s_win_idx].astype(np.float32)),
                (cf_sub, sv["fill_mid"][s_win_idx].astype(np.float32)),
                (cf_sub, sv["fill_top"][s_win_idx].astype(np.float32)),
            )
            best_view_val = -1.0
            best_view_shift = 0.0
            best_view_far = -1.0
            for c_sub, s_win_desc in view_pairs:
                # (5, L) similarity matrix
                sim_mat = c_sub @ s_win_desc.T
                # Mean across 5 subsequence positions for each shift anchor: (M',)
                mean_sim = np.mean(sim_mat[np.arange(5)[None, :], idx_5], axis=1)
                bp = int(np.argmax(mean_sim))
                bv = float(mean_sim[bp])
                if bv > best_view_val:
                    best_view_val = bv
                    best_view_shift = float(shifts_s[bp])
                    far_mask = np.abs(shifts_s - best_view_shift) >= 0.16
                    best_view_far = float(mean_sim[far_mask].max()) if np.any(far_mask) else -1.0
            cam_results.append((best_view_val, cname, best_view_shift, best_view_far))

        if not cam_results:
            continue
        cam_results.sort(key=lambda x: x[0], reverse=True)
        top_sim, best_cam, best_shift, far_best = cam_results[0]
        sec_cam_sim = cam_results[1][0] if len(cam_results) >= 2 else -1.0

        # Distinct camera AND sharp relative residual drop at the timing peak (reject static/ambiguous windows)
        if top_sim < 0.92:
            continue
        if (top_sim - sec_cam_sim) < 0.04 and (1.0 - top_sim) > 0.25 * max(1e-6, 1.0 - sec_cam_sim):
            continue
        if far_best > -0.5:
            # Best timing shift must cut residual error by at least 38% vs any shift >=160ms away
            if (1.0 - top_sim) > 0.62 * max(1e-7, 1.0 - far_best):
                continue

        nearby = min(matched_sound, key=lambda w: abs(w["source_s"] - mid_t))
        if abs(nearby["source_s"] - mid_t) > max(2.5, source_dur / 35.0):
            continue
        audio_offset = float(nearby["candidate_minus_source_s"])
        pic_minus_aud = best_shift + audio_offset
        rows.append({
            "third": min(3, 1 + int(3 * mid_t / source_dur)),
            "camera": best_cam,
            "candidate_s": round(mid_t, 4),
            "source_s": round(mid_t + best_shift, 4),
            "audio_offset_s": round(audio_offset, 5),
            "offset_s": round(float(pic_minus_aud), 5),
            "similarity": round(float(top_sim), 5),
            "method": "subseq5",
        })

    observed_thirds = {r["third"] for r in rows}
    if observed_thirds != {1, 2, 3}:
        missing = {1, 2, 3} - observed_thirds
        fallback_rows = _sift_viewport_fallback(cand_path, atlas, sound_windows, missing, cand_dur)
        rows.extend(fallback_rows)
        rows.sort(key=lambda r: r["candidate_s"])
        observed_thirds = {r["third"] for r in rows}

    if not rows:
        return {
            "av_observations": [],
            "observed_thirds": [],
            "av_sync_pass_rate": 0.0,
            "median_offset_s": None,
            "max_abs_offset_s": None,
        }

    raw_pass = mean(abs(r["offset_s"]) <= AV_SYNC_TOLERANCE_S for r in rows)
    # Strict third-coverage coupling: missing thirds cannot hide out-of-sync segments
    pass_rate = raw_pass if observed_thirds == {1, 2, 3} else raw_pass * (len(observed_thirds) / 3.0)
    diffs = [r["offset_s"] for r in rows]
    return {
        "av_observations": rows,
        "observed_thirds": sorted(observed_thirds),
        "av_sync_pass_rate": round(float(pass_rate), 5),
        "raw_window_pass_rate": round(float(raw_pass), 5),
        "median_offset_s": round(float(median(diffs)), 5),
        "max_abs_offset_s": round(float(max(abs(x) for x in diffs)), 5),
    }


def measure_candidate_programmatic(
    task_id: str,
    video_path: str | Path,
    cand_sha256: str,
    *,
    force_refresh: bool = False,
) -> dict[str, Any]:
    """Run (or load cached) programmatic audio, camera trace, speaker visibility, and AV sync measurements."""
    prog_dir = CACHE_DIR / "p07_prog"
    prog_dir.mkdir(parents=True, exist_ok=True)
    cache_file = prog_dir / f"{task_id}_{cand_sha256[:16]}_{RULE_VERSION}.json"
    if not force_refresh and cache_file.is_file():
        try:
            cached = read_json(cache_file)
            if cached.get("candidate_sha256") == cand_sha256 and cached.get("rule_version") == RULE_VERSION:
                return cached
        except Exception:
            pass

    atlas = load_task_atlas(task_id)
    info = ffprobe_info(video_path)
    cand_dur = float(info["duration_s"])

    cand_audio = extract_mono_pcm(video_path, sr=AUDIO_RATE) if info["has_audio"] else np.zeros(0, dtype=np.float64)
    audio_res = measure_audio_alignment(atlas["ref_audio"], cand_audio, atlas["source_dur"])
    valid_centers = [t for t in atlas["av_centers"] if t + 0.55 < min(atlas["source_dur"], cand_dur)]
    _, coarse_frames, fine_t, fine_frames = decode_coarse_and_fine_pyav(
        video_path, coarse_fps=atlas["coarse_fps"], fine_centers=valid_centers, half_window_s=0.35
    )
    trace, cam_stats = match_camera_trace(coarse_frames, atlas)
    av_res = measure_av_sync(video_path, fine_t, fine_frames, atlas, audio_res["sound_windows"], cand_dur)

    speaker_vis = None
    if atlas["profile"] == "meeting":
        speaker_vis = compute_meeting_speaker_visibility(
            task_id, trace, atlas["coarse_fps"], atlas["source_dur"]
        )

    result = {
        "task_id": task_id,
        "profile": atlas["profile"],
        "rule_version": RULE_VERSION,
        "candidate_sha256": cand_sha256,
        "duration_s": round(cand_dur, 4),
        "source_duration_s": atlas["source_dur"],
        "width": info["width"],
        "height": info["height"],
        "fps": round(float(info["fps"]), 3),
        "has_audio": info["has_audio"],
        "audio": audio_res,
        "cameras": cam_stats,
        "av_sync": av_res,
        "speaker_visibility": speaker_vis,
    }
    write_json(cache_file, result)
    return result


# ---------------------------------------------------------------------------
# Blinded Gemini 4 Neon Directing & Event Review
# ---------------------------------------------------------------------------

def build_neon_parts(
    task_id: str,
    video_path: str | Path,
    cand_dur: float,
    contract: dict[str, Any],
) -> list[dict[str, Any]]:
    """Build anonymized video+audio+prompt parts for Gemini 4 Neon review."""
    profile = contract["rubric_profile"]
    pkt = get_task_packet_dir(task_id)
    instruction_text = load_task_instruction(task_id, pkt).strip()
    events = contract["events"]
    dim_names = list(contract["rubric"]["dimensions"].keys())

    # 1. Encode focused event clips (4 fps, 360p, with audio) around each frozen event window
    event_clip_parts: list[dict[str, Any]] = []
    event_bytes_total = 0
    for ev in events:
        lo = max(0.0, float(ev["start_s"]) - 0.5)
        hi = min(cand_dur, float(ev["end_s"]) + 0.5)
        if hi - lo < 0.2:
            event_clip_parts.append(
                text_part(
                    f"Event {ev['id']} (source window {ev['start_s']}-{ev['end_s']}s, kind={ev['kind']}): "
                    f"candidate video ended at {cand_dur:.2f}s, so this window is completely missing (level MUST be 0)."
                )
            )
            continue
        clip_bytes = encode_video_clip(
            video_path,
            start_s=lo,
            duration_s=hi - lo,
            fps=4.0,
            max_height=360,
            crf=28,
            include_audio=True,
            max_bytes=800 * 1024,
        )
        event_bytes_total += len(clip_bytes)
        event_clip_parts.append(
            text_part(
                f"High-FPS Event Clip {ev['id']} (kind={ev['kind']}, source reference window {ev['start_s']}-{ev['end_s']}s, "
                f"candidate clip start={lo:.2f}s, end={hi:.2f}s, duration={hi - lo:.2f}s; "
                f"source reference observation: {ev['observation']}; source visible cameras: {ev.get('visible_cameras', [])}):"
            )
        )
        event_clip_parts.append(inline_part("video/mp4", clip_bytes))

    # 2. Encode full-program timeline overview with audio within remaining budget (keep total <= 13.5 MB)
    overview_budget = max(3 * 1024 * 1024, int(13.5 * 1024 * 1024) - event_bytes_total)
    init_fps = 1.0 if cand_dur <= 360 else 0.75
    init_h = 360 if cand_dur <= 360 else 288
    overview_bytes = encode_video_clip(
        video_path,
        start_s=0.0,
        duration_s=cand_dur,
        fps=init_fps,
        max_height=init_h,
        crf=30,
        include_audio=True,
        max_bytes=overview_budget,
    )

    dim_schema_example = {
        d: {
            "level": 3,
            "reason": "Explain strengths, weaknesses, and cross-segment evidence grounded in the anchor scale",
            "evidence": [
                {"start": 10.0, "end": 15.0, "observation": "visible/audible fact", "outcome": "support|defect|observed"}
            ],
        }
        for d in dim_names
    }
    first_ev = events[0]
    prompt = f"""You are a rigorous, objective expert evaluator for FrontierCutBench P07 (Multi-Cam Directing). Blind-review the candidate program below: first watch the full program timeline with original audio, then inspect each high-FPS key event clip.

[Profile-Specific Directing Guidance ({profile})]
{SCENE_GUIDANCE[profile]}

[Strict Evaluation Principles]
1. Base every judgment strictly on what you actually see and hear; NEVER fabricate camera cuts, reactions, or actions that do not occur.
2. Carefully verify whether the candidate performs motivated multi-camera switching: if the program stays locked on a single fixed camera for all or nearly all of its duration, performs mechanical unmotivated round-robin switching, lingers on irrelevant subjects or obstructed views, or suffers noticeable A/V desynchronization, you MUST strictly lower the corresponding dimension and event levels according to the anchors.
3. Dimension `level` is an integer 0-5 (mapped to 0 / 15 / 35 / 60 / 80 / 100 points):
   - 0: Core directing function missing (black screen / unrelated footage / impossible to follow).
   - 1: Only sporadically legible and unusable (e.g., locked on a single uninformative camera or widespread wrong cuts).
   - 2: Partially usable, but the viewer frequently has to guess (e.g., leaning heavily on a single wide shot, or repeatedly missing key handoffs/actions).
   - 3: Followable from start to finish, but needs clear rework (multiple late cuts, insufficient angle clarity, or awkward pacing).
   - 4: Delivery-ready with only minor localized polish needed (MUST provide positive evidence across early, middle, and late segments).
   - 5: Near-flawless broadcast-grade directing (very high bar; requires verified cross-segment excellence with virtually no errors).
4. Per-event `director_events` `level` is an integer 0-4 (mapped to 0 / 20 / 45 / 70 / 100% credit):
   - 0: Target subject, action, handoff, or result is completely unseen, cut away from, black, or truncated/missing during this window.
   - 1: Only a brief blur or severely delayed fragment; the viewer cannot clearly read the core action/handoff.
   - 2: Roughly inferable but has a critical gap (e.g., shows only one participant without the handoff partner, clearly late cut, or distant wide framing where details are hard to read).
   - 3: Core process is visible with only minor timing or framing imperfections (e.g., half a beat late, or legible wide shot missing closer detail).
   - 4: Core action, subject, and original audio are completely clear throughout the window with natural, well-timed cutting or holding.
   - Every event MUST include `source_s` (strictly within `[start_s, end_s]`), `candidate_start`, `candidate_end` (strictly within `[0, {cand_dur:.3f}]`), and concrete visible/audible `evidence`.
5. Core Delivery Gate `gate`: Set `failed=true` ONLY when core program delivery completely fails (e.g., full black screen, unrelated footage, no valid program content, or severe truncation rendering the program incomplete), with timestamped evidence.
6. Independent Technical Incidents `incidents`: Record ONLY independently localized technical/rendering failures NOT already penalized in dimensions/events. Allowed `code` values are strictly limited to:
   - `render_gap` (black frames / frozen video / rendering gaps)
   - `export_overlay` (export watermarks / unauthorized overlays / error banners)
   - `unrequested_audio` (unauthorized background music / noise / audio bleed)
   - `duplicate_block` (repeated video block / jump-back replay)
   NEVER place editorial directing flaws (e.g., poor cutting or missing a speaker) into `incidents` to avoid double-counting. Return `[]` if no independent technical incident exists.
   Severity tiers: `minor` (2 pts), `visible` (5 pts), `major` (12 pts), `misleading` (25 pts), `systemic` (45 pts). Merge incidents sharing the same root cause into one entry.
7. All timestamps `start`/`end` MUST fall strictly within `[0, {cand_dur:.3f}]`. Provide 2-3 concise evidence items spanning different parts of the video per dimension without verbose repetition.

[Task Brief]
{instruction_text}

[Candidate Video Actual Duration]
{cand_dur:.3f}s (target duration range: {contract['duration_range_s'][0]:.2f}-{contract['duration_range_s'][1]:.2f}s)

[Frozen Rubric Dimensions & 0-5 Anchors]
{json.dumps(contract["rubric"], ensure_ascii=False, indent=2)}

[Frozen Source Program Key Events ({len(events)} items; evaluate every item with exact matching ID)]
{json.dumps(events, ensure_ascii=False, indent=2)}

[Output Format: STRICT JSON]
{{
  "summary": "2-3 sentences summarizing overall visuals, camera switching behavior, and A/V coherence",
  "gate": {{
    "failed": false,
    "reason": "",
    "evidence": [{{"start": 0.0, "end": 3.0, "observation": "brief verification observation"}}]
  }},
  "dimensions": {json.dumps(dim_schema_example, ensure_ascii=False)},
  "director_events": [
    {{
      "id": "{first_ev['id']}",
      "level": 3,
      "source_s": {round(0.5 * (first_ev['start_s'] + first_ev['end_s']), 2)},
      "candidate_start": {first_ev['start_s']},
      "candidate_end": {first_ev['end_s']},
      "evidence": "concrete visible frame and original audio evidence"
    }}
  ],
  "incidents": []
}}"""

    parts: list[dict[str, Any]] = [
        text_part(prompt),
        text_part(f"[Full Candidate Program Timeline with Original Audio] (0.00s-{cand_dur:.2f}s)"),
        inline_part("video/mp4", overview_bytes),
        *event_clip_parts,
    ]
    return parts


def validate_and_normalize_neon_review(
    raw_review: dict[str, Any],
    contract: dict[str, Any],
    cand_dur: float,
) -> dict[str, Any]:
    """Validate Neon JSON output strictly against contract dimensions and events."""
    if not isinstance(raw_review, dict):
        raise ValueError("Neon review is not a JSON object")

    gate_in = raw_review.get("gate") or {}
    gate_failed = bool(gate_in.get("failed", False))
    gate_reason = str(gate_in.get("reason") or "").strip()
    gate_ev = []
    for w in gate_in.get("evidence") or []:
        if not isinstance(w, dict):
            continue
        obs = str(w.get("observation") or "").strip()
        if not obs:
            continue
        a = max(0.0, min(cand_dur, float(w.get("start", 0.0))))
        b = max(a, min(cand_dur, float(w.get("end", a))))
        gate_ev.append({"start": round(a, 2), "end": round(b, 2), "observation": obs})
    if gate_failed and not gate_reason:
        gate_reason = gate_ev[0]["observation"] if gate_ev else "Core gate failed"

    expected_dims = list(contract["rubric"]["dimensions"].keys())
    dims_in = raw_review.get("dimensions") or {}
    if set(dims_in.keys()) != set(expected_dims):
        raise ValueError(f"Dimension mismatch: got {sorted(dims_in.keys())}, expected {sorted(expected_dims)}")

    dims_out: dict[str, Any] = {}
    for d in expected_dims:
        entry = dims_in[d]
        lvl = int(entry["level"])
        if not 0 <= lvl <= 5:
            raise ValueError(f"Dimension {d} level out of range: {lvl}")
        reason = str(entry.get("reason") or "").strip()
        ev_list = []
        for w in entry.get("evidence") or []:
            if not isinstance(w, dict):
                continue
            obs = str(w.get("observation") or "").strip()
            if not obs:
                continue
            a = max(0.0, min(cand_dur, float(w.get("start", 0.0))))
            b = max(a, min(cand_dur, float(w.get("end", a))))
            outcome = str(w.get("outcome") or "observed").strip().lower()
            if outcome not in ("support", "defect", "observed"):
                outcome = "observed"
            ev_list.append({"start": round(a, 2), "end": round(b, 2), "observation": obs, "outcome": outcome})
        dims_out[d] = {
            "level": lvl,
            "anchor_credit": ANCHORS_6[lvl],
            "reason": reason,
            "evidence": ev_list,
        }

    expected_events = {e["id"]: e for e in contract["events"]}
    ev_rows_in = raw_review.get("director_events") or []
    by_id = {str(r.get("id")): r for r in ev_rows_in if isinstance(r, dict)}
    if set(by_id.keys()) != set(expected_events.keys()):
        raise ValueError(
            f"Director event ID mismatch: missing={sorted(set(expected_events) - set(by_id))}, "
            f"extra={sorted(set(by_id) - set(expected_events))}"
        )

    events_out: list[dict[str, Any]] = []
    for anchor in contract["events"]:
        eid = anchor["id"]
        item = by_id[eid]
        lvl = int(item["level"])
        if not 0 <= lvl <= 4:
            # Clamp cleanly only if model accidentally emitted 5 on 0-4 scale? No — fail loudly unless bounded
            raise ValueError(f"Event {eid} level out of 0..4 range: {lvl}")
        # If candidate is truncated before event start, force level=0 strictly!
        if cand_dur < float(anchor["start_s"]) + 0.2:
            lvl = 0
        src_s = float(item.get("source_s", 0.5 * (anchor["start_s"] + anchor["end_s"])))
        src_s = max(float(anchor["start_s"]), min(float(anchor["end_s"]), src_s))
        c_start = max(0.0, min(cand_dur, float(item.get("candidate_start", anchor["start_s"]))))
        c_end = max(c_start, min(cand_dur, float(item.get("candidate_end", anchor["end_s"]))))
        ev_text = str(item.get("evidence") or "").strip()
        if not ev_text:
            raise ValueError(f"Event {eid} missing evidence text")
        events_out.append({
            "id": eid,
            "kind": anchor["kind"],
            "level": lvl,
            "credit": ANCHORS_5[lvl],
            "source_s": round(src_s, 3),
            "candidate_start": round(c_start, 3),
            "candidate_end": round(c_end, 3),
            "evidence": ev_text,
        })

    raw_incidents = raw_review.get("incidents") or []
    inc_points, kept_incidents = deduplicate_incidents(
        raw_incidents, cand_dur, allowed_codes=ALLOWED_L3_INCIDENT_CODES
    )

    return {
        "summary": str(raw_review.get("summary") or "").strip(),
        "gate": {"failed": gate_failed, "reason": gate_reason, "evidence": gate_ev},
        "dimensions": dims_out,
        "director_events": events_out,
        "incidents": kept_incidents,
        "incident_points": inc_points,
    }


def run_neon_review(
    task_id: str,
    video_path: str | Path,
    cand_dur: float,
    contract: dict[str, Any],
    *,
    force_refresh: bool = False,
) -> dict[str, Any]:
    """Run blinded Gemini 4 Neon review (cached via core.neon_client.call_neon_json)."""
    parts = build_neon_parts(task_id, video_path, cand_dur, contract)
    resp = call_neon_json(
        parts,
        cache_namespace="p07_neon_review",
        rule_version=RULE_VERSION,
        thinking_level="MEDIUM",
        max_output_tokens=16000,
        temperature=0.0,
        force_refresh=force_refresh,
    )
    normalized = validate_and_normalize_neon_review(resp["parsed"], contract, cand_dur)
    return {
        "cache_key": resp["cache_key"],
        "cached": resp.get("cached", False),
        "modelVersion": resp.get("modelVersion"),
        "usageMetadata": resp.get("usageMetadata"),
        "review": normalized,
    }


# ---------------------------------------------------------------------------
# Profile Coupling Formula Scoring
# ---------------------------------------------------------------------------

def compute_p07_score(
    contract: dict[str, Any],
    prog: dict[str, Any],
    neon_review: dict[str, Any],
) -> tuple[float, dict[str, Any]]:
    """Apply exact profile coupling formula for meeting, performance, and demonstration."""
    profile = contract["rubric_profile"]
    cand_dur = float(prog["duration_s"])
    lo_s, hi_s = contract["duration_range_s"]
    dur_pen = duration_penalty(cand_dur, lo_s, hi_s, step_s=1.0, pts_per_step=2)
    inc_pen = int(neon_review["incident_points"])
    deduction_total = dur_pen + inc_pen

    gate = neon_review["gate"]
    if gate["failed"]:
        return 0.0, {
            "profile": profile,
            "gate_failed": True,
            "gate_reason": gate["reason"],
            "duration_penalty": dur_pen,
            "incident_penalty": inc_pen,
            "deduction_total": deduction_total,
        }

    clock = clamp01(float(prog["av_sync"]["av_sync_pass_rate"]))
    sound = clamp01(float(prog["audio"]["original_audio_fraction"]))
    av_audio_gate = min(clock, sound)

    by_kind: dict[str, list[float]] = defaultdict(list)
    for ev in neon_review["director_events"]:
        by_kind[ev["kind"]].append(float(ev["credit"]))
    criteria = {k: round(float(mean(v)), 5) for k, v in sorted(by_kind.items())}

    dims = neon_review["dimensions"]
    dim_credits = {k: float(v["anchor_credit"]) for k, v in dims.items()}

    if profile == "meeting":
        vis_map = prog["speaker_visibility"]["visibility"]
        if set(vis_map.keys()) != set(contract["speaker_ids"]):
            raise ValueError(f"Speaker visibility mismatch: {sorted(vis_map)} vs {sorted(contract['speaker_ids'])}")
        mean_sp_vis = mean(clamp01(float(x)) for x in vis_map.values())
        handoff_coupled = min(criteria["handoff"], dim_credits["orientation"])
        reaction_coupled = min(criteria["reaction"], dim_credits["interaction"])
        cont = dim_credits["continuity"]
        components = [mean_sp_vis, handoff_coupled, reaction_coupled, cont]
        raw_base = 100.0 * mean(components) * av_audio_gate
        final = round2(max(0.0, raw_base - deduction_total))
        factors = {
            "profile": profile,
            "speaker_visibility": vis_map,
            "mean_speaker_visibility": round(mean_sp_vis, 5),
            "criteria": criteria,
            "dimension_credits": dim_credits,
            "coupled_components": {
                "speaker_visibility": round(mean_sp_vis, 5),
                "handoff_orientation_min": round(handoff_coupled, 5),
                "reaction_interaction_min": round(reaction_coupled, 5),
                "continuity": round(cont, 5),
            },
            "clock_pass_rate": clock,
            "original_audio_fraction": sound,
            "av_audio_gate": round(av_audio_gate, 5),
            "raw_before_deduction": round(raw_base, 3),
            "duration_penalty": dur_pen,
            "incident_penalty": inc_pen,
            "deduction_total": deduction_total,
        }
        return final, factors

    elif profile in ("performance", "demonstration"):
        categories = (
            ("phrasing", "playing", "response")
            if profile == "performance"
            else ("setup", "action", "result")
        )
        local_keys = ("phrasing", "playing") if profile == "performance" else ("action", "result")
        for k in local_keys:
            if k not in criteria:
                raise ValueError(f"Missing required event category {k!r} for {profile}")
        local_min = min(criteria[k] for k in local_keys)
        contribution = mean(criteria.values())
        composition = math.sqrt(dim_credits["continuity"] * dim_credits["selection"])
        raw_base = 100.0 * local_min * math.sqrt(contribution * composition) * av_audio_gate
        final = round2(max(0.0, raw_base - deduction_total))
        # Also record S4 diagnostic value for reference
        s4_diag = round2(max(0.0, 70.0 * local_min * av_audio_gate - deduction_total))
        factors = {
            "profile": profile,
            "criteria": criteria,
            "local_min_keys": list(local_keys),
            "local_min": round(local_min, 5),
            "mean_criteria": round(contribution, 5),
            "dimension_credits": dim_credits,
            "composition_geo_mean": round(composition, 5),
            "clock_pass_rate": clock,
            "original_audio_fraction": sound,
            "av_audio_gate": round(av_audio_gate, 5),
            "raw_before_deduction": round(raw_base, 3),
            "duration_penalty": dur_pen,
            "incident_penalty": inc_pen,
            "deduction_total": deduction_total,
            "s4_diagnostic_score": s4_diag,
        }
        return final, factors
    else:
        raise ValueError(f"Unsupported P07 profile: {profile!r}")


# ---------------------------------------------------------------------------
# Single-slot evaluation orchestrator
# ---------------------------------------------------------------------------

def evaluate_slot(
    slot: dict[str, Any],
    *,
    prog_only: bool = False,
    force_refresh: bool = False,
    write_receipt: bool = True,
) -> dict[str, Any]:
    """Evaluate a single (task_id, system) P07 slot and persist its score receipt."""
    task_id = slot["task_id"]
    system = slot["system"]
    contract = load_contract(task_id)
    profile = contract["rubric_profile"]

    if slot["status"] == "terminal_zero":
        receipt = {
            "family": "P07",
            "task_id": task_id,
            "profile": profile,
            "system": system,
            "status": "terminal_zero",
            "score": 0.0,
            "rule_version": RULE_VERSION,
            "manifest_sha256": slot.get("manifest_sha256", ""),
            "candidate_sha256": slot.get("candidate_sha256"),
            "terminal_zero": slot.get("terminal_zero"),
        }
        if write_receipt:
            save_receipt("P07", task_id, system, receipt)
        return receipt

    if slot["status"] != "ready":
        return {
            "family": "P07",
            "task_id": task_id,
            "profile": profile,
            "system": system,
            "status": slot["status"],
            "score": None,
            "rule_version": RULE_VERSION,
        }

    video_path = Path(slot["video_path"])
    cand_sha = slot.get("candidate_sha256") or sha256_file(video_path)

    # Check existing valid receipt unless force_refresh or prog_only
    if not force_refresh and not prog_only and write_receipt:
        existing = load_receipt("P07", task_id, system)
        if (
            existing
            and existing.get("status") == "scored"
            and existing.get("rule_version") == RULE_VERSION
            and existing.get("candidate_sha256") == cand_sha
        ):
            return existing

    t0 = time.time()
    try:
        prog = measure_candidate_programmatic(task_id, video_path, cand_sha, force_refresh=force_refresh)
        if prog_only:
            return {
                "family": "P07",
                "task_id": task_id,
                "profile": profile,
                "system": system,
                "status": "prog_only",
                "candidate_sha256": cand_sha,
                "programmatic": prog,
                "elapsed_s": round(time.time() - t0, 2),
            }

        neon_bundle = run_neon_review(
            task_id, video_path, float(prog["duration_s"]), contract, force_refresh=force_refresh
        )
        score, factors = compute_p07_score(contract, prog, neon_bundle["review"])

        receipt = {
            "family": "P07",
            "task_id": task_id,
            "profile": profile,
            "system": system,
            "status": "scored",
            "score": score,
            "rule_version": RULE_VERSION,
            "manifest_sha256": slot.get("manifest_sha256", ""),
            "candidate_sha256": cand_sha,
            "video_path": str(video_path),
            "duration_s": prog["duration_s"],
            "factors": factors,
            "programmatic": {
                "audio_fraction": prog["audio"]["original_audio_fraction"],
                "audio_matched_windows": prog["audio"]["matched_windows"],
                "audio_active_windows": prog["audio"]["active_windows"],
                "highpass_150hz_diagnostic_fraction": prog["audio"]["highpass_150hz_diagnostic_fraction"],
                "av_sync_pass_rate": prog["av_sync"]["av_sync_pass_rate"],
                "av_observed_thirds": prog["av_sync"]["observed_thirds"],
                "av_window_count": len(prog["av_sync"]["av_observations"]),
                "av_median_offset_s": prog["av_sync"]["median_offset_s"],
                "av_max_abs_offset_s": prog["av_sync"]["max_abs_offset_s"],
                "cameras": prog["cameras"],
                "speaker_visibility": prog["speaker_visibility"],
            },
            "neon": {
                "cache_key": neon_bundle["cache_key"],
                "cached": neon_bundle["cached"],
                "modelVersion": neon_bundle["modelVersion"],
                "usageMetadata": neon_bundle["usageMetadata"],
                "review": neon_bundle["review"],
            },
            "elapsed_s": round(time.time() - t0, 2),
        }
        if write_receipt:
            save_receipt("P07", task_id, system, receipt)
        return receipt
    except Exception as exc:
        err_receipt = {
            "family": "P07",
            "task_id": task_id,
            "profile": profile,
            "system": system,
            "status": "error",
            "score": None,
            "rule_version": RULE_VERSION,
            "manifest_sha256": slot.get("manifest_sha256", ""),
            "candidate_sha256": cand_sha,
            "video_path": str(video_path),
            "error": f"{type(exc).__name__}: {exc}",
            "elapsed_s": round(time.time() - t0, 2),
        }
        if write_receipt:
            save_receipt("P07", task_id, system, err_receipt)
        return err_receipt


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def run_full(args: argparse.Namespace) -> None:
    tasks = args.tasks.split(",") if args.tasks else get_family_tasks("P07")
    systems = args.systems.split(",") if args.systems else None
    slots = collect_family_candidates("P07", task_ids=tasks, systems=systems)
    active = [s for s in slots if s["status"] in ("ready", "terminal_zero")]
    pending = [s for s in slots if s["status"] not in ("ready", "terminal_zero")]
    print(
        f"[P07 run] Tasks={len(tasks)}, ready+tz={len(active)}, pending={len(pending)}, workers={args.workers}",
        flush=True,
    )

    # Pre-warm atlases for ready tasks
    ready_tasks = sorted({s["task_id"] for s in active if s["status"] == "ready"})
    for tid in ready_tasks:
        load_task_atlas(tid)

    t0 = time.time()
    def _worker(slot: dict[str, Any]) -> dict[str, Any]:
        res = evaluate_slot(
            slot,
            prog_only=args.prog_only,
            force_refresh=args.force_refresh,
            write_receipt=(not args.prog_only),
        )
        print(
            f"  [{res['status']:13s}] {slot['task_id']} {slot['system']:14s} "
            f"score={res.get('score')} ({res.get('elapsed_s', 0):.1f}s)",
            flush=True,
        )
        return res

    run_parallel(active, _worker, max_workers=args.workers)
    if not args.prog_only:
        summary = summarize_family("P07", write_report=True)
        print(f"[P07 run] Done in {time.time() - t0:.1f}s. Summary: {json.dumps(summary, ensure_ascii=False)}", flush=True)
    else:
        print(f"[P07 run] Programmatic check done in {time.time() - t0:.1f}s.", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="FrontierCutBench P07 Multi-cam Directing unified evaluator")
    parser.add_argument("--mode", choices=("run", "summary"), required=True)
    parser.add_argument("--tasks", type=str, default=None, help="Comma-separated task IDs")
    parser.add_argument("--systems", type=str, default=None, help="Comma-separated system IDs")
    parser.add_argument("--workers", type=int, default=6, help="Worker concurrency")
    parser.add_argument("--prog-only", action="store_true", help="Run only programmatic AV/camera checks")
    parser.add_argument("--force-refresh", action="store_true", help="Ignore caches and recompute")
    args = parser.parse_args()

    if args.mode == "run":
        run_full(args)
    elif args.mode == "summary":
        summary = summarize_family("P07", write_report=True)
        print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
