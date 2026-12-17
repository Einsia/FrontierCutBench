"""Unified Gemini 4 Neon + Programmatic MIR evaluator for P06 (L2 Beat-Synced Montage, 30 tasks).

Scoring architecture:
  1. Hard Gate (`music_ok`):
     - 0.25s window FFT normalized cross-correlation vs Input/music.wav (min corr 0.90)
     - Audible gap <= 0.25s, max time shift <= 0.25s, head/tail & video duration diff <= 0.25s
     - Failure -> 0.00 (scored 0 with exact numeric proof)
  2. Programmatic Video, Source-Clip & Dual-Annotator GT Rhythm Audit:
     - Shot cut / dissolve detection at 5 fps
     - Source clip matching at 2 fps (detects exact clip segment reuse & unauthorized speed-warping)
     - Dual-annotator refined GT evaluation (`p06_gt_refined_v1.json`):
       * Tier 1: Core consensus cues (Annotator A ∩ Annotator B after lag-aligned MIR refinement)
       * Tier 2: Best-of-Two-Annotators F1 = max(F1_annotator_a_phrase, F1_annotator_b_macro) — uses F1
         (not raw Recall) to prevent spam over-cutting
       * Anti-gaming diagnostics: robotic fixed-interval cutting & mindless loudness-peak chasing
         vs weak/anacrusis/harmonic phrase response
  3. Gemini 4 Neon Full-Video Audiovisual Adjudication:
     - Watches candidate video WITH synchronized audio + receives refined dual-annotator GT & audit table
     - Verifies whether missed cuts have valid in-shot motion hits, judges energy/mood arc,
       mechanical pacing, jump cuts, and clip reuse
     - Outputs deduplicated independent incidents with exact timestamps & root_cause_id
  4. Multiplicative Survival Formula:
     - SURVIVAL = {minor: 0.98, visible: 0.95, major: 0.75, misleading: 0.50, systemic: 0.25}
     - score = round2(100 * prod(SURVIVAL[sev] for sev in editorial_incidents) - tech_deduction)
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from statistics import mean, median, pstdev
import subprocess
import sys
import threading
import time
import traceback
from typing import Any

import numpy as np
from scipy.signal import correlate

EVAL_ROOT = Path(__file__).resolve().parents[1]
if str(EVAL_ROOT) not in sys.path:
    sys.path.insert(0, str(EVAL_ROOT))

from frontiercutbench.core.media_utils import (
    FFMPEG_BIN,
    FFPROBE_BIN,
    encode_video_clip,
    ffprobe_info,
)
from frontiercutbench.core.neon_client import call_neon_json, inline_part, run_parallel, text_part
from frontiercutbench.core.paths import (
    REF_ROOT,
    collect_family_candidates,
    get_task_packet_dir,
    load_task_instruction,
    read_json,
    sha256_file,
)
from frontiercutbench.core.scoring_base import (
    PENALTY,
    load_receipt,
    round2,
    save_receipt,
    summarize_family,
)

FAMILY = "P06"
RULE_VERSION = "p06-neon-v2"
GT_PATH = REF_ROOT / "p06_annotations/p06_gt_refined_v1.json"

SURVIVAL = {
    "minor": 0.98,
    "visible": 0.95,
    "major": 0.75,
    "misleading": 0.50,
    "systemic": 0.25,
}
SEV_RANK = {"minor": 1, "visible": 2, "major": 3, "misleading": 4, "systemic": 5}

EDITORIAL_CODES = {
    "rhythm_beat_miss",
    "mechanical_or_spam_cut",
    "energy_mood_mismatch",
    "continuity_jump_cut",
    "clip_reuse_or_speed",
}
TECH_CODES = {"tech_defect"}
ALL_CODES = EDITORIAL_CODES | TECH_CODES

# Audio verification constants (0.25s window alignment)
AUDIO_RATE = 8000
AUDIO_WINDOW = AUDIO_RATE // 4      # 0.25s
AUDIO_SEARCH = AUDIO_RATE // 2      # ±0.50s
MIN_AUDIO_CORR = 0.90
TOL_MUSIC_OK = 0.250001

# In-memory thread-safe caches per task (reference audio + source clip descriptors)
_CACHE_LOCK = threading.Lock()
_GT_DATA: dict[str, Any] | None = None
_REF_AUDIO_CACHE: dict[str, tuple[int, float, np.ndarray]] = {}
_SRC_CLIPS_CACHE: dict[str, list[dict[str, Any]]] = {}


def load_gt_data() -> dict[str, Any]:
    global _GT_DATA
    if _GT_DATA is None:
        _GT_DATA = read_json(GT_PATH)
    return _GT_DATA


# ==============================================================================
# 1. AUDIO COVERAGE HARD GATE
# ==============================================================================
def _rms_dbfs(signal: np.ndarray) -> float | None:
    if len(signal) == 0:
        return None
    power = float(np.mean(signal.astype("float64") ** 2))
    return round(10.0 * math.log10(power), 1) if power > 0 else None


def decode_audio_8k(path: str | Path) -> tuple[int, float, np.ndarray]:
    """Decode audio stream at 8kHz mono float32 with stream start_time & duration."""
    probe = json.loads(
        subprocess.check_output(
            [
                FFPROBE_BIN, "-v", "error", "-select_streams", "a:0",
                "-show_entries", "stream=start_time,duration",
                "-show_entries", "format=duration",
                "-of", "json", str(path),
            ]
        ).decode("utf-8")
    )
    streams = probe.get("streams") or []
    if not streams:
        return 0, 0.0, np.zeros(0, dtype=np.float32)
    astream = streams[0]
    start_s = float(astream.get("start_time") or 0.0)
    dur_s = float(astream.get("duration") or probe.get("format", {}).get("duration") or 0.0)
    raw = subprocess.check_output(
        [
            FFMPEG_BIN, "-nostdin", "-v", "error", "-threads", "1",
            "-i", str(path), "-map", "0:a:0", "-ac", "1", "-ar", str(AUDIO_RATE),
            "-c:a", "pcm_f32le", "-f", "f32le", "-",
        ]
    )
    samples = np.frombuffer(raw, dtype="<f4")
    if dur_s > 0:
        samples = samples[: int(round(dur_s * AUDIO_RATE))]
    else:
        dur_s = len(samples) / AUDIO_RATE
    return int(round(start_s * AUDIO_RATE)), dur_s, samples


def get_ref_audio(task_id: str, music_path: Path) -> tuple[int, float, np.ndarray]:
    with _CACHE_LOCK:
        if task_id in _REF_AUDIO_CACHE:
            return _REF_AUDIO_CACHE[task_id]
    val = decode_audio_8k(music_path)
    with _CACHE_LOCK:
        _REF_AUDIO_CACHE[task_id] = val
    return val


def check_music_ok(
    ref_start: int,
    ref_dur: float,
    ref: np.ndarray,
    cand_path: str | Path,
    cand_video_dur: float,
) -> dict[str, Any]:
    """0.25s-window music alignment hard gate."""
    c_start, c_dur, cand = decode_audio_8k(cand_path)
    if len(cand) < AUDIO_RATE // 4:
        return {
            "music_ok": False,
            "fail_reason": "missing_or_empty_audio_stream",
            "audible_gap_s": round(ref_dur, 3),
            "max_abs_shift_s": None,
            "audio_start_s": round(c_start / AUDIO_RATE, 3),
            "audio_duration_s": round(c_dur, 3),
            "source_duration_s": round(ref_dur, 3),
            "video_duration_s": round(cand_video_dur, 3),
            "matched_windows": 0,
            "total_windows": 0,
        }

    origin = c_start - ref_start
    n_ref = len(ref)
    n_cand = len(cand)
    audible_gap = 0.0
    max_shift = 0.0
    matched_cnt = 0
    low_cnt = 0
    unmatched_ranges: list[tuple[float, float]] = []
    min_corr = 1.0
    total_w = 0

    for start in range(0, n_ref, AUDIO_WINDOW):
        total_w += 1
        original = ref[start : start + AUDIO_WINDOW].astype("float64")
        size = len(original)
        w_start = start / AUDIO_RATE
        w_end = (start + size) / AUDIO_RATE
        ref_db = _rms_dbfs(original)

        if size < AUDIO_RATE // 20 or float(np.std(original)) < 10 ** (-65.0 / 20.0):
            low_cnt += 1
            continue

        target = original - original.mean()
        first = max(0, start - origin - AUDIO_SEARCH)
        last = min(n_cand, start - origin + AUDIO_SEARCH + size)
        search = cand[first:last].astype("float64")
        if len(search) < size:
            if ref_db is not None and ref_db > -45.0:
                audible_gap += w_end - w_start
                unmatched_ranges.append((round(w_start, 2), round(w_end, 2)))
            continue

        sums = np.r_[0.0, np.cumsum(search)]
        sums2 = np.r_[0.0, np.cumsum(search ** 2)]
        var = sums2[size:] - sums2[:-size] - (sums[size:] - sums[:-size]) ** 2 / size
        denom = np.sqrt(float(target @ target) * np.maximum(0.0, var))
        corr = np.divide(
            correlate(search, target, mode="valid", method="fft"),
            denom,
            out=np.full(len(denom), -1.0),
            where=denom > 1e-10,
        )
        idx = int(np.argmax(corr))
        best_c = min(1.0, float(corr[idx]))
        if best_c < MIN_AUDIO_CORR:
            if ref_db is not None and ref_db > -45.0:
                audible_gap += w_end - w_start
                unmatched_ranges.append((round(w_start, 2), round(w_end, 2)))
        else:
            matched_cnt += 1
            min_corr = min(min_corr, best_c)
            off = abs((first + idx + origin - start) / AUDIO_RATE)
            if off > max_shift:
                max_shift = off

    audio_start_s = c_start / AUDIO_RATE
    end_err = abs(c_dur + audio_start_s - ref_dur)
    vid_err = abs(cand_video_dur - ref_dur)

    reasons = []
    if audible_gap > TOL_MUSIC_OK:
        reasons.append(f"audible_gap={audible_gap:.2f}s>0.25s")
    if max_shift > TOL_MUSIC_OK:
        reasons.append(f"max_shift={max_shift:.2f}s>0.25s")
    if abs(audio_start_s) > TOL_MUSIC_OK:
        reasons.append(f"audio_start={audio_start_s:.2f}s>0.25s")
    if end_err > TOL_MUSIC_OK:
        reasons.append(f"audio_end_err={end_err:.2f}s>0.25s")
    if vid_err > TOL_MUSIC_OK:
        reasons.append(f"video_dur_err={vid_err:.2f}s>0.25s")

    return {
        "music_ok": len(reasons) == 0,
        "fail_reason": "; ".join(reasons) if reasons else None,
        "audible_gap_s": round(audible_gap, 3),
        "max_abs_shift_s": round(max_shift, 4),
        "min_correlation": round(min_corr, 4) if matched_cnt else 0.0,
        "audio_start_s": round(audio_start_s, 3),
        "audio_duration_s": round(c_dur, 3),
        "source_duration_s": round(ref_dur, 3),
        "video_duration_s": round(cand_video_dur, 3),
        "matched_windows": matched_cnt,
        "low_energy_windows": low_cnt,
        "total_windows": total_w,
        "unmatched_sample": unmatched_ranges[:8],
    }


# ==============================================================================
# 2. FAST VIDEO CUT DETECTION, SOURCE CLIP REUSE & SPEED CHECK
# ==============================================================================
def decode_rgb_frames(path: str | Path, fps: float, w: int, h: int) -> np.ndarray:
    """Decode video to (N, H, W, 3) uint8 array via ffmpeg pipe."""
    cmd = [
        FFMPEG_BIN, "-nostdin", "-v", "error", "-threads", "2",
        "-i", str(path), "-vf", f"fps={fps},scale={w}:{h}",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    raw = subprocess.check_output(cmd)
    frame_bytes = w * h * 3
    n = len(raw) // frame_bytes
    if n == 0:
        return np.zeros((0, h, w, 3), dtype=np.uint8)
    return np.frombuffer(raw[: n * frame_bytes], dtype=np.uint8).reshape(n, h, w, 3)


def _frame_vecs(frames: np.ndarray) -> np.ndarray:
    """Convert (N, H, W, 3) uint8 to L2-normalized zero-mean float32 vectors."""
    if len(frames) == 0:
        return np.zeros((0, 1), dtype=np.float32)
    flat = frames.reshape(len(frames), -1).astype(np.float32)
    flat -= flat.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(flat, axis=1, keepdims=True)
    flat /= np.maximum(norms, 1e-6)
    return flat


def get_source_clips(task_id: str, clips_dir: Path) -> list[dict[str, Any]]:
    with _CACHE_LOCK:
        if task_id in _SRC_CLIPS_CACHE:
            return _SRC_CLIPS_CACHE[task_id]
    clips = []
    if clips_dir.is_dir():
        mp4s = sorted(clips_dir.glob("*.mp4"))
    else:
        mp4s = []
    for mp4 in mp4s:
        fr = decode_rgb_frames(mp4, fps=2.0, w=48, h=27)
        vecs = _frame_vecs(fr)
        clips.append({"name": mp4.name, "vecs": vecs, "fps": 2.0, "n": len(vecs)})
    with _CACHE_LOCK:
        _SRC_CLIPS_CACHE[task_id] = clips
    return clips


def detect_cuts_and_tech(cand_path: str | Path, dur_s: float) -> dict[str, Any]:
    """Detect visual cuts/dissolves, black frames, and static freeze segments at 5 fps."""
    fps = 5.0
    frames = decode_rgb_frames(cand_path, fps=fps, w=96, h=54)
    n = len(frames)
    if n < 3:
        return {"cuts": [], "black_s": dur_s, "freeze_runs": [], "visual_energy_by_sec": []}

    arr = frames.astype(np.float32) / 255.0
    # Per-frame luma for black detection
    luma = arr.mean(axis=(1, 2, 3))
    black_s = float(np.sum(luma < 0.03)) / fps

    # Frame-to-frame L1 pixel diff + coarse color histogram diff + brightness-invariant cosine diff
    l1_diff = np.abs(np.diff(arr, axis=0)).mean(axis=(1, 2, 3))

    # Brightness-invariant zero-mean cosine diff (crucial for dark night/stage videos)
    vecs = _frame_vecs(frames)
    cos_sim = np.sum(vecs[:-1] * vecs[1:], axis=1)
    cos_diff = np.clip(1.0 - cos_sim, 0.0, 2.0)

    # Color histogram (4x4x4 = 64 bins) for robust cut detection
    q = (frames // 64).astype(np.int32)
    idx_bin = q[..., 0] * 16 + q[..., 1] * 4 + q[..., 2]
    hists = np.zeros((n, 64), dtype=np.float32)
    for i in range(n):
        hists[i] = np.bincount(idx_bin[i].ravel(), minlength=64)
    hists /= float(96 * 54)
    hist_diff = 0.5 * np.abs(np.diff(hists, axis=0)).sum(axis=1)

    # Combined visual transition score (catches hard cuts & clean scene swaps even in dark scenes)
    score = 0.35 * l1_diff + 0.35 * hist_diff + 0.30 * np.minimum(cos_diff, 1.0)
    med = float(np.median(score))
    mad = float(np.median(np.abs(score - med))) + 1e-4
    thr = max(0.18, med + 4.5 * mad)

    raw_cuts = []
    for i in range(len(score)):
        is_bright_cut = score[i] >= thr and (hist_diff[i] >= 0.14 or l1_diff[i] >= 0.18)
        is_dark_cut = cos_diff[i] >= max(0.42, float(np.median(cos_diff)) + 4.5 * (float(np.median(np.abs(cos_diff - np.median(cos_diff)))) + 1e-4))
        if is_bright_cut or is_dark_cut:
            # Cut occurs between frame i and i+1 -> timestamp (i + 1) / fps
            t_cut = round((i + 1) / fps, 2)
            if 0.35 <= t_cut <= dur_s - 0.35:
                raw_cuts.append((t_cut, float(max(score[i], 0.6 * cos_diff[i]))))

    # Merge cuts within 0.35s (dissolves / multi-frame transitions) keeping peak frame
    cuts: list[float] = []
    if raw_cuts:
        grp = [raw_cuts[0]]
        for item in raw_cuts[1:]:
            if item[0] - grp[-1][0] <= 0.38:
                grp.append(item)
            else:
                best = max(grp, key=lambda x: x[1])
                cuts.append(best[0])
                grp = [item]
        cuts.append(max(grp, key=lambda x: x[1])[0])

    # Detect sustained frozen/still frames (l1_diff < 0.0025 for >= 1.6s)
    freeze_runs = []
    run_start = None
    for i, d in enumerate(l1_diff):
        if d < 0.0025:
            if run_start is None:
                run_start = i
        else:
            if run_start is not None:
                length_s = (i - run_start) / fps
                if length_s >= 1.6:
                    freeze_runs.append((round(run_start / fps, 2), round(i / fps, 2)))
                run_start = None
    if run_start is not None and (len(l1_diff) - run_start) / fps >= 1.6:
        freeze_runs.append((round(run_start / fps, 2), round(len(l1_diff) / fps, 2)))

    # Motion/visual energy per second (for climax energy alignment audit)
    sec_motion = []
    step = int(fps)
    for s0 in range(0, len(l1_diff), step):
        seg = l1_diff[s0 : s0 + step]
        if len(seg):
            sec_motion.append(round(float(np.median(seg)), 4))

    return {
        "cuts": cuts,
        "black_s": round(black_s, 2),
        "freeze_runs": freeze_runs[:8],
        "sec_motion_median": round(float(np.median(l1_diff)), 4) if len(l1_diff) else 0.0,
    }


def check_source_reuse_and_speed(
    task_id: str,
    clips_dir: Path,
    cand_path: str | Path,
) -> dict[str, Any]:
    """Match 2fps candidate frames to source clips to detect segment reuse & speed warping."""
    clips = get_source_clips(task_id, clips_dir)
    if not clips:
        return {"source_matched_frac": 0.0, "reused_segments": [], "speed_anomalies": [], "clips_used": 0}

    c_frames = decode_rgb_frames(cand_path, fps=2.0, w=48, h=27)
    c_vecs = _frame_vecs(c_frames)
    n = len(c_vecs)
    if n < 4:
        return {"source_matched_frac": 0.0, "reused_segments": [], "speed_anomalies": [], "clips_used": 0}

    best_clip = np.full(n, -1, dtype=np.int32)
    best_src_idx = np.full(n, -1, dtype=np.int32)
    best_sim = np.full(n, -1.0, dtype=np.float32)

    for ci, cl in enumerate(clips):
        if cl["n"] == 0:
            continue
        sim_mat = c_vecs @ cl["vecs"].T  # (n, m)
        idx_m = np.argmax(sim_mat, axis=1)
        val_m = sim_mat[np.arange(n), idx_m]
        better = val_m > best_sim
        best_sim[better] = val_m[better]
        best_clip[better] = ci
        best_src_idx[better] = idx_m[better]

    valid = best_sim >= 0.88
    matched_frac = float(np.mean(valid))
    used_clips = sorted({clips[c]["name"] for c, v in zip(best_clip, valid) if v and c >= 0})

    # Detect contiguous source runs -> check reuse and speed slope
    runs = []
    i = 0
    while i < n:
        if not valid[i]:
            i += 1
            continue
        ci = int(best_clip[i])
        j = i + 1
        while j < n and valid[j] and int(best_clip[j]) == ci and abs(int(best_src_idx[j]) - int(best_src_idx[j - 1])) <= 4:
            j += 1
        if j - i >= 3:  # >= 1.5s run
            c_t0, c_t1 = i / 2.0, (j - 1) / 2.0
            s_t0, s_t1 = int(best_src_idx[i]) / 2.0, int(best_src_idx[j - 1]) / 2.0
            cand_len = c_t1 - c_t0
            src_len = s_t1 - s_t0
            slope = src_len / cand_len if cand_len > 0 else 1.0
            runs.append({
                "clip": clips[ci]["name"],
                "cand_span": [round(c_t0, 2), round(c_t1, 2)],
                "src_span": [round(min(s_t0, s_t1), 2), round(max(s_t0, s_t1), 2)],
                "slope": round(slope, 2),
                "len_s": round(cand_len, 2),
            })
        i = j

    # Check overlapping source spans across non-adjacent candidate runs -> clip reuse!
    reused = []
    for a_idx in range(len(runs)):
        ra = runs[a_idx]
        for b_idx in range(a_idx + 1, len(runs)):
            rb = runs[b_idx]
            if ra["clip"] != rb["clip"]:
                continue
            ov = min(ra["src_span"][1], rb["src_span"][1]) - max(ra["src_span"][0], rb["src_span"][0])
            if ov >= 1.0:
                reused.append({
                    "clip": ra["clip"],
                    "first_cand": ra["cand_span"],
                    "repeat_cand": rb["cand_span"],
                    "overlap_s": round(ov, 2),
                })

    # Check sustained speed anomalies (slope outside [0.78, 1.25] for >= 2.5s)
    speed_anomalies = []
    for r in runs:
        if r["len_s"] >= 2.5 and (r["slope"] < 0.78 or r["slope"] > 1.25):
            speed_anomalies.append({
                "clip": r["clip"],
                "cand_span": r["cand_span"],
                "measured_speed": r["slope"],
            })

    # Also extract source-clip change boundaries to supplement dark/dissolve cuts
    clip_transitions = []
    for ra, rb in zip(runs, runs[1:]):
        if ra["clip"] != rb["clip"] and rb["cand_span"][0] - ra["cand_span"][1] <= 1.5:
            t_mid = round(0.5 * (ra["cand_span"][1] + rb["cand_span"][0]), 2)
            clip_transitions.append(t_mid)

    return {
        "source_matched_frac": round(matched_frac, 3),
        "clips_used": len(used_clips),
        "total_source_clips": len(clips),
        "clip_transitions_s": clip_transitions[:45],
        "reused_segments": reused[:6],
        "speed_anomalies": speed_anomalies[:6],
    }


# ==============================================================================
# 3. DUAL-ANNOTATOR REFINED GT RHYTHM & ANTI-GAMING AUDIT
# ==============================================================================
def _match_1to1(a: list[float], b: list[float], tol: float) -> list[tuple[int, int, float]]:
    pairs = []
    for i, ta in enumerate(a):
        for j, tb in enumerate(b):
            d = ta - tb
            if abs(d) <= tol:
                pairs.append((abs(d), d, i, j))
    pairs.sort()
    ua, ub, out = set(), set(), []
    for _, d, i, j in pairs:
        if i not in ua and j not in ub:
            ua.add(i)
            ub.add(j)
            out.append((i, j, d))
    return out


def audit_rhythm_against_gt(cuts: list[float], dur_s: float, gt_task: dict[str, Any]) -> dict[str, Any]:
    """Compare detected visual cuts against refined dual-annotator GTs and run anti-gaming checks."""
    a_cues = [c["refined_t"] for c in gt_task["annotator_a_phrase_cues"]]
    b_cues = [c["refined_t"] for c in gt_task["annotator_b_macro_cues"]]
    core_cues = [c["time_s"] for c in gt_task["core_consensus_cues"]]

    # Soft/anacrusis + harmonic phrase cues across both annotator sets
    soft_a = [c["refined_t"] for c in gt_task["annotator_a_phrase_cues"] if c["event_type"] != "strong_downbeat"]
    soft_b = [c["refined_t"] for c in gt_task["annotator_b_macro_cues"] if c["event_type"] != "strong_downbeat"]

    def prf(refs: list[float], tol: float = 0.28):
        m = _match_1to1(cuts, refs, tol)
        p = len(m) / len(cuts) if cuts else 0.0
        r = len(m) / len(refs) if refs else 0.0
        f1 = 2 * p * r / (p + r) if (p + r) else 0.0
        return round(p, 3), round(r, 3), round(f1, 3), m

    pa, ra, f1a, ma = prf(a_cues, 0.28)
    pb, rb, f1b, mb = prf(b_cues, 0.28)
    _, rc, _, mc = prf(core_cues, 0.32)

    matched_core_idx = {j for _, j, _ in mc}
    missed_core = [core_cues[j] for j in range(len(core_cues)) if j not in matched_core_idx]
    hit_core = [core_cues[j] for j in sorted(matched_core_idx)]

    best_f1 = max(f1a, f1b)
    best_style = "annotator_a_phrase" if f1a >= f1b else "annotator_b_macro"

    # Soft/weak-phrase hit rate
    soft_refs = soft_a if best_style == "annotator_a_phrase" else soft_b
    _, r_soft, _, _ = prf(soft_refs, 0.32)

    # Shot interval regularity -> detect robotic fixed-interval cutting!
    bounds = [0.0] + sorted(cuts) + [dur_s]
    gaps = [round(b - a, 2) for a, b in zip(bounds, bounds[1:]) if b - a > 0.05]
    gap_mean = float(mean(gaps)) if gaps else dur_s
    gap_cv = float(pstdev(gaps) / gap_mean) if len(gaps) >= 3 and gap_mean > 0 else 0.0

    # Longest consecutive near-equal shot run (within ±0.25s of run median)
    max_eq_run = 1
    if len(gaps) >= 3:
        cur_run = 1
        for i in range(1, len(gaps)):
            if abs(gaps[i] - gaps[i - 1]) <= 0.25:
                cur_run += 1
                max_eq_run = max(max_eq_run, cur_run)
            else:
                cur_run = 1

    # Anti-gaming flags
    spam_overcut = (
        len(cuts) > max(2.2 * max(len(a_cues), 6), 24)
        and max(pa, pb) < 0.28
    ) or (len(cuts) >= 12 and gap_mean < 1.5 and max(pa, pb) < 0.30)

    mechanical_grid = (
        (len(cuts) >= 5 and max_eq_run >= 4 and gap_cv < 0.22)
        or (len(cuts) >= 5 and gap_cv < 0.16 and best_f1 < 0.30)
    )

    undercut_static = len(cuts) <= max(1, int(round(len(b_cues) * 0.25)))

    return {
        "n_cuts": len(cuts),
        "cuts_s": [round(x, 2) for x in cuts[:45]],
        "mean_shot_s": round(gap_mean, 2),
        "gap_cv": round(gap_cv, 3),
        "max_equal_gap_run": max_eq_run,
        "annotator_a_style": {"precision": pa, "recall": ra, "f1": f1a, "n_gt": len(a_cues)},
        "annotator_b_style": {"precision": pb, "recall": rb, "f1": f1b, "n_gt": len(b_cues)},
        "best_style": best_style,
        "best_style_f1": round(best_f1, 3),
        "core_consensus": {
            "n_core": len(core_cues),
            "hit_rate": rc,
            "hit_times": hit_core,
            "missed_times": missed_core,
        },
        "soft_phrase_hit_rate": r_soft,
        "flags": {
            "spam_overcut": bool(spam_overcut),
            "mechanical_grid": bool(mechanical_grid),
            "undercut_static": bool(undercut_static),
        },
    }


# ==============================================================================
# 4. GEMINI 4 NEON AUDIOVISUAL ADJUDICATION & MULTIPLICATIVE SURVIVAL SCORING
# ==============================================================================
def build_neon_prompt(
    task_id: str,
    instruction: str,
    gt_task: dict[str, Any],
    rhythm_audit: dict[str, Any],
    clip_audit: dict[str, Any],
    tech_audit: dict[str, Any],
) -> str:
    core_lines = [
        f"  - {c['time_s']:.2f}s ({c['event_type']})"
        for c in gt_task["core_consensus_cues"]
    ]
    a_lines = [
        f"{c['refined_t']:.2f}s[{c['event_type'][:4]}]"
        for c in gt_task["annotator_a_phrase_cues"]
    ]
    b_lines = [
        f"{c['refined_t']:.2f}s[{c['event_type'][:4]}]"
        for c in gt_task["annotator_b_macro_cues"]
    ]

    return f"""You are an expert audiovisual evaluator for FrontierCutBench P06 (Beat-Synced Montage). Strictly following the independent-defect multiplicative scoring rubric, watch AND **listen** to the entire attached candidate video and return an objective scoring receipt backed by exact timestamped evidence.

[Task Information]
- Task ID: {task_id} · {gt_task.get('title', '')}
- Music Track Duration: {gt_task['duration_s']:.2f}s (reference tempo ~{gt_task['tempo_bpm']:.0f} BPM)
- Task Brief: {instruction[:700]}

[Refined Dual-Annotator Musical Cut Ground Truth (loudness-noise filtered; distinguishes strong downbeats vs. soft/anacrusis and harmonic phrase cues)]
- Tier 1 · Dual-Annotator Core Consensus Cues ({len(core_lines)} points; regardless of editing style, these should receive a clear cut or strong in-shot motion hit):
{chr(10).join(core_lines) if core_lines else '  (The two annotators had slight phase offsets between anacrusis and downbeats on this track; judge holistically using both reference styles below.)'}
- Style A · Annotator A (phrase-level style, {len(a_lines)} cues): {', '.join(a_lines)}
- Style B · Annotator B (macro-section style, {len(b_lines)} cues): {', '.join(b_lines)}
  (Cue tags: strong = strong downbeat/accent, soft = anacrusis/soft phrase onset, harm = harmonic/melodic phrase change, paus = pause/return)

[Programmatic Objective Audit (for verification; do NOT fabricate unobserved events)]
- Audio Track Hard Gate: PASSED (original music intact with no audible gaps or time shifts).
- Detected Cuts ({rhythm_audit['n_cuts']} total, mean shot length {rhythm_audit['mean_shot_s']}s, interval CV={rhythm_audit['gap_cv']}, longest consecutive near-equal-interval run={rhythm_audit['max_equal_gap_run']}):
  {rhythm_audit['cuts_s']}
- Style Alignment (uses F1 to prevent spam over-cutting from inflating recall):
  * Style A (Annotator A phrase-level): P={rhythm_audit['annotator_a_style']['precision']}, R={rhythm_audit['annotator_a_style']['recall']}, F1={rhythm_audit['annotator_a_style']['f1']}
  * Style B (Annotator B macro-section): P={rhythm_audit['annotator_b_style']['precision']}, R={rhythm_audit['annotator_b_style']['recall']}, F1={rhythm_audit['annotator_b_style']['f1']}
  * Best Style F1={rhythm_audit['best_style_f1']} ({rhythm_audit['best_style']}); Core consensus cut hit rate={rhythm_audit['core_consensus']['hit_rate']} (uncut core cues: {rhythm_audit['core_consensus']['missed_times']}); Soft/harmonic phrase hit rate={rhythm_audit['soft_phrase_hit_rate']}
- Automated Anti-Gaming Flags: spam_overcut={rhythm_audit['flags']['spam_overcut']}, mechanical_grid={rhythm_audit['flags']['mechanical_grid']}, undercut_static={rhythm_audit['flags']['undercut_static']}
- Source Clip Audit: source clips used {clip_audit['clips_used']}/{clip_audit['total_source_clips']}; suspected reused segments={clip_audit['reused_segments']}; suspected speed anomalies={clip_audit['speed_anomalies']}
- Technical Audit: total black frames={tech_audit['black_s']}s, static freeze runs={tech_audit['freeze_runs']}

[Strict Evaluation Rules (be rigorous; do not inflate scores)]
1. **Fair Treatment of Both Styles**: Both tight phrase-level cutting (closer to Style A) and macro-section breathing pacing (closer to Style B) are valid. If a core consensus cue has no hard cut, check whether a clear in-shot motion accent or camera hit responds to the beat — if so, do not penalize it as a miss. If neither a cut nor a visual motion accent occurs and the edit feels dull or ignores major downbeats, drops, or soft-phrase transitions, you MUST penalize it.
2. **Strictly Penalize Two Anti-Gaming / "Pseudo-Beat-Sync" Failure Modes**:
   - **Mechanical Equal-Interval Cutting / Spam Over-Cutting** (`mechanical_or_spam_cut`): Mechanically cutting every N seconds regardless of musical phrasing/mood, or rapid fragmented spam cutting (e.g., frantic 1.0–1.5s cuts with no breathing room). Assign `systemic` or `misleading` when pervasive across the edit, or `major` when locally prominent.
   - **Volume-Peak Chasing / Energy & Mood Mismatch** (`energy_mood_mismatch`): Mindlessly chasing raw loudness peaks while ignoring anacrusis, musical pauses, or melodic/harmonic phrase turns; or pairing high-energy climax/drum sections with static, low-energy footage, or cramming frantic visuals into calm intros/outros.
3. **Editorial & Compliance Defect Categories**:
   - **Core Rhythm Misalignment / Missed Transitions** (`rhythm_beat_miss`): Off-beat, sluggish, or unresponsive editing across key drops, drum entries, transitions, or endings.
   - **Continuity Jump Cuts & Jarring Transitions** (`continuity_jump_cut`): Same-angle action jump cuts, unmotivated dissolves/transitions, or prolonged visual monotony with repetitive framing.
   - **Source Clip Reuse or Unauthorized Speed/Freeze** (`clip_reuse_or_speed`): Reusing the same source clip segment against instructions, unauthorized speed-ramping/slow-motion, or freezing frames to pad duration.
   - **Independent Technical Defect** (`tech_defect`): Black frames, rendering corruption, aspect-ratio stretching/distortion, or audio glitches/pops (deducted separately as technical points; do NOT double-count as an editorial defect).
4. **Independent Root Causes — Never Double-Count the Same Issue**: Assign each independent defect a unique `root_cause_id` and select one of the 5 severity tiers (multiplicative survival factors):
   - `minor` (×0.98): Minor localized blemish (isolated secondary beat off by ~0.2s, single slightly rough cut)
   - `visible` (×0.95): First-watch noticeable localized issue (1–2 missed notable transitions, one slightly sluggish passage)
   - `major` (×0.75): Structural defect clearly hurting viewing quality (clear climax energy mismatch, multiple missed core consensus cues, jarring same-angle jump cut, clear source segment reuse, localized mechanical/spam cutting)
   - `misleading` (×0.50): Rhythm breakdown across more than half the edit, severe spam over-cutting, pervasive equal-interval grid cutting, or extensive clip reuse/speed warping
   - `systemic` (×0.25): Complete lack of musicality throughout the video (ignores musical structure end-to-end, fully robotic/random cutting, or almost no editing)
5. **Strict Scoring Scale Standards (err on the side of rigor)**:
   - **Objective Alignment Floors**: If programmatic best style F1 < 0.35 and most core cues have neither cuts nor clear in-shot motion hits, `rhythm_beat_miss` MUST be at least `major` (if F1 < 0.20 or off-beat nearly throughout, assign `misleading`). If detected cuts exceed 1.8× Annotator A's cue count with precision < 0.35, `mechanical_or_spam_cut` MUST be at least `major`. If the edit completely ignores soft/anacrusis/harmonic transitions or mismatches climax energy, `energy_mood_mismatch` MUST be at least `visible` (`major` for an obvious climax mismatch).
   - **Craft Quality Score Bands**:
     * Exceptional craft (72–85): Rare publication-grade beat-synced edit with strong musicality, escalating climax energy, nearly all core cues hit, and zero structural defects (only 1–2 `minor`/`visible` notes).
     * High-craft (58–68): Strong, watchable edit with solid musical response and pacing, containing ~1 `major` plus 2–3 `visible`/`minor` issues.
     * Mid-craft (35–55): Average or uneven edit with partial off-beat stretches, flat climax pacing, or somewhat fragmented cutting (~2–3 `major` plus several `visible` issues).
     * Weak (<35, typically 10–30): Extensive off-beat editing, spam over-cutting, mechanical equal-interval grid, or major clip reuse/speed violations (`systemic`, or `misleading` + `major`).

Return STRICT JSON matching the schema below (no extra text outside the JSON):
{{
  "matched_style_assessment": "annotator_a_phrase | annotator_b_macro | mixed | off_beat",
  "overall_summary": "1-2 sentence objective audiovisual assessment (strengths first, then key defects)",
  "core_cue_checks": [
    {{"time_s": 0.0, "response": "cut | motion_hit | missed", "note": "brief audiovisual observation"}}
  ],
  "incidents": [
    {{
      "code": "rhythm_beat_miss | mechanical_or_spam_cut | energy_mood_mismatch | continuity_jump_cut | clip_reuse_or_speed | tech_defect",
      "root_cause_id": "short_unique_root_cause_id_e.g._rc_climax_mismatch",
      "severity": "minor | visible | major | misleading | systemic",
      "start": 0.0,
      "end": 10.0,
      "observation": "specific audiovisual facts observed at these timestamps",
      "cause": "root cause",
      "impact": "impact on rhythm and viewing experience"
    }}
  ]
}}"""


def compute_p06_score(
    neon_parsed: dict[str, Any],
    dur_s: float,
    rhythm_audit: dict[str, Any],
    clip_audit: dict[str, Any],
    tech_audit: dict[str, Any],
) -> tuple[float, list[dict[str, Any]], list[dict[str, Any]], int]:
    """Apply multiplicative survival formula with deduplication & anti-gaming guardrails."""
    raw_incs = neon_parsed.get("incidents") or []
    editorial_incs: list[dict[str, Any]] = []
    tech_incs: list[dict[str, Any]] = []
    seen_roots: set[str] = set()
    seen_spans: set[tuple[str, float, float]] = set()

    for inc in raw_incs:
        if not isinstance(inc, dict):
            continue
        code = str(inc.get("code") or "").strip()
        sev = str(inc.get("severity") or "").lower().strip()
        if code not in ALL_CODES or sev not in SURVIVAL:
            continue
        obs = str(inc.get("observation") or inc.get("cause") or "").strip()
        if not obs:
            continue
        rc = str(inc.get("root_cause_id") or "").strip() or f"{code}_{len(editorial_incs)+len(tech_incs)+1}"
        st = max(0.0, float(inc.get("start", 0.0)))
        en = min(dur_s + 0.5, max(st, float(inc.get("end", st))))
        span_key = (code, round(st, 0), round(en, 0))
        if rc in seen_roots or span_key in seen_spans:
            continue
        seen_roots.add(rc)
        seen_spans.add(span_key)

        item = {
            "code": code,
            "root_cause_id": rc,
            "severity": sev,
            "survival": SURVIVAL[sev],
            "legacy_points": PENALTY[sev],
            "start": round(st, 2),
            "end": round(en, 2),
            "observation": obs,
            "cause": str(inc.get("cause") or "").strip(),
            "impact": str(inc.get("impact") or "").strip(),
            "source": "neon",
        }
        if code in TECH_CODES:
            tech_incs.append(item)
        else:
            editorial_incs.append(item)

    # Objective programmatic guardrails (enforce rubric strictness without double-counting)
    existing_by_code = {x["code"]: x for x in editorial_incs}

    def _ensure_floor(code: str, min_sev: str, rc_id: str, obs: str, cause: str, impact: str):
        cur = existing_by_code.get(code)
        if cur is None:
            item = {
                "code": code,
                "root_cause_id": rc_id,
                "severity": min_sev,
                "survival": SURVIVAL[min_sev],
                "legacy_points": PENALTY[min_sev],
                "start": 0.0,
                "end": round(dur_s, 2),
                "observation": obs,
                "cause": cause,
                "impact": impact,
                "source": "programmatic_guardrail",
            }
            editorial_incs.append(item)
            existing_by_code[code] = item
        elif SEV_RANK[cur["severity"]] < SEV_RANK[min_sev]:
            cur["severity"] = min_sev
            cur["survival"] = SURVIVAL[min_sev]
            cur["legacy_points"] = PENALTY[min_sev]
            cur["observation"] = cur["observation"] + f" [Programmatic floor verification: {obs}]"

    # Compute Neon-verified core cue response rate (allows valid in-shot motion hits)
    core_checks = neon_parsed.get("core_cue_checks") or []
    if core_checks:
        neon_core_resp = sum(1 for c in core_checks if str(c.get("response", "")).lower() in ("cut", "motion_hit")) / len(core_checks)
    else:
        neon_core_resp = rhythm_audit["core_consensus"]["hit_rate"]

    # 1. Objective rhythm alignment floor (blocks polite over-scoring when F1 is genuinely poor)
    best_f1 = rhythm_audit["best_style_f1"]
    if rhythm_audit["flags"]["undercut_static"] and neon_core_resp < 0.50:
        _ensure_floor(
            "rhythm_beat_miss", "misleading", "prog_undercut_static",
            f"Only {rhythm_audit['n_cuts']} visual cuts detected across the full edit, with core cue response rate {neon_core_resp:.0%}.",
            "Severely under-cut edit that barely progresses with musical structure",
            "Static and sluggish pacing throughout, failing the core beat-synced montage requirement",
        )
    elif best_f1 < 0.20 and neon_core_resp < 0.45:
        _ensure_floor(
            "rhythm_beat_miss", "misleading", "prog_severe_offbeat",
            f"Programmatic best style F1={best_f1:.3f}, core cue response rate {neon_core_resp:.0%}.",
            "Visual cuts are broadly misaligned with musical downbeats and phrase boundaries",
            "Noticeably off-beat across more than half of the edit with weak rhythmic cohesion",
        )
    elif best_f1 < 0.36 and neon_core_resp < 0.65:
        _ensure_floor(
            "rhythm_beat_miss", "major", "prog_low_f1_rhythm",
            f"Programmatic best style F1={best_f1:.3f} (A={rhythm_audit['annotator_a_style']['f1']}, B={rhythm_audit['annotator_b_style']['f1']}), core response {neon_core_resp:.0%}.",
            "Low cut precision or recall relative to both valid rhythmic reference styles",
            "Significantly weakens rhythmic impact and audiovisual tightness",
        )

    # 2. Extreme spam overcutting / restless fragmented cutting (e.g., 63 cuts in 60s)
    max_p = max(rhythm_audit["annotator_a_style"]["precision"], rhythm_audit["annotator_b_style"]["precision"])
    n_a = max(rhythm_audit["annotator_a_style"]["n_gt"], 6)
    if rhythm_audit["flags"]["spam_overcut"]:
        sev = "misleading" if (rhythm_audit["n_cuts"] > 2.8 * n_a and max_p < 0.22) else "major"
        _ensure_floor(
            "mechanical_or_spam_cut", sev, "prog_spam_overcut",
            f"Excessive cut count detected ({rhythm_audit['n_cuts']} cuts, mean shot length {rhythm_audit['mean_shot_s']}s, precision {max_p:.2f}).",
            "Hyper-fragmented cutting lacking musical breathing room and phrasing hierarchy",
            "Visually chaotic and indicative of high-frequency cut spamming",
        )
    elif rhythm_audit["n_cuts"] > 1.8 * n_a and max_p < 0.35:
        _ensure_floor(
            "mechanical_or_spam_cut", "visible", "prog_overcut",
            f"Overly dense cutting detected ({rhythm_audit['n_cuts']} cuts vs {n_a} phrase-style reference cues, precision {max_p:.2f}).",
            "Too many redundant cuts without clear musical motivation",
            "Dilutes contrast on primary beats and reduces rhythmic breathing room",
        )

    # 3. Confirmed robotic fixed-interval cutting
    if rhythm_audit["flags"]["mechanical_grid"]:
        _ensure_floor(
            "mechanical_or_spam_cut", "major", "prog_mechanical_grid",
            f"Detected {rhythm_audit['max_equal_gap_run']} consecutive near-equal-interval shots (CV={rhythm_audit['gap_cv']}), F1={best_f1:.3f}.",
            "Mechanical fixed-interval cutting unresponsive to musical phrasing or mood",
            "Produces a rigid, robotic edit contrary to beat-synced montage goals",
        )

    # 4. Confirmed substantial clip reuse (>= 2.5s exact source overlap) or unauthorized speed change
    total_reuse_s = sum(r["overlap_s"] for r in clip_audit["reused_segments"])
    if total_reuse_s >= 2.5:
        first_r = clip_audit["reused_segments"][0]
        sev = "major" if total_reuse_s >= 4.0 else "visible"
        _ensure_floor(
            "clip_reuse_or_speed", sev, "prog_clip_reuse",
            f"Programmatic matching detected {total_reuse_s:.1f}s of reused footage from source clip {first_r['clip']}.",
            "Unauthorized reuse of the same source clip segment",
            "Creates repetitive visuals and violates the non-reuse requirement",
        )
    if clip_audit["speed_anomalies"]:
        sa = clip_audit["speed_anomalies"][0]
        _ensure_floor(
            "clip_reuse_or_speed", "major", "prog_speed_change",
            f"Programmatic speed audit detected {sa['clip']} playing at {sa['measured_speed']}x during {sa['cand_span'][0]}-{sa['cand_span'][1]}s.",
            "Unauthorized playback speed alteration of source footage",
            "Violates the requirement to preserve original source clip playback speed",
        )

    # 5. Sustained black screen (>= 1.5s) as independent technical deduction
    tech_ded = sum(PENALTY[x["severity"]] for x in tech_incs)
    if tech_audit["black_s"] >= 1.5 and not tech_incs:
        sev = "major" if tech_audit["black_s"] >= 4.0 else "visible"
        tech_incs.append({
            "code": "tech_defect",
            "root_cause_id": "prog_black_frames",
            "severity": sev,
            "survival": SURVIVAL[sev],
            "legacy_points": PENALTY[sev],
            "start": 0.0,
            "end": round(dur_s, 2),
            "observation": f"Programmatic audit detected {tech_audit['black_s']:.1f}s of cumulative black frames.",
            "cause": "Rendering or transition gap producing noticeable black frames",
            "impact": "Directly disrupts visual continuity",
            "source": "programmatic_guardrail",
        })
        tech_ded += PENALTY[sev]

    # Multiplicative survival score formula
    surv_prod = 1.0
    for inc in editorial_incs:
        surv_prod *= SURVIVAL[inc["severity"]]
    score = round2(100.0 * surv_prod - tech_ded)
    return score, editorial_incs, tech_incs, tech_ded


# ==============================================================================
# 5. SINGLE CANDIDATE EVALUATION ENTRYPOINT
# ==============================================================================
def evaluate_one(
    cand: dict[str, Any],
    *,
    force: bool = False,
    save_to_scores: bool = True,
) -> dict[str, Any]:
    t0 = time.time()
    task_id = cand["task_id"]
    system = cand["system"]
    video_path = cand.get("video_path")

    # Terminal zero / missing candidate handling (matches P05/P07/P08)
    if cand.get("status") == "terminal_zero" or not video_path or not Path(video_path).is_file():
        if cand.get("status") == "terminal_zero":
            rec = {
                "family": FAMILY,
                "task_id": task_id,
                "system": system,
                "status": "terminal_zero",
                "score": 0.0,
                "rule_version": RULE_VERSION,
                "candidate_sha256": cand.get("candidate_sha256"),
                "reason": cand.get("terminal_reason") or "verified_terminal_zero",
                "scored_at": datetime.now(timezone.utc).isoformat(),
            }
            if save_to_scores:
                save_receipt(FAMILY, task_id, system, rec)
            return rec
        return {
            "family": FAMILY,
            "task_id": task_id,
            "system": system,
            "status": "missing",
            "score": None,
            "rule_version": RULE_VERSION,
        }

    cand_sha = cand.get("candidate_sha256") or sha256_file(video_path)
    if save_to_scores and not force:
        prev = load_receipt(FAMILY, task_id, system)
        if (
            prev
            and prev.get("status") in ("scored", "terminal_zero")
            and prev.get("rule_version") == RULE_VERSION
            and prev.get("candidate_sha256") == cand_sha
        ):
            return prev

    try:
        gt_all = load_gt_data()
        gt_task = gt_all["tasks"][task_id]
        pkt_dir = get_task_packet_dir(task_id)
        music_path = pkt_dir / "Input/music.wav"
        clips_dir = pkt_dir / "Input/clips"
        instruction = load_task_instruction(task_id, pkt_dir)

        info = ffprobe_info(video_path)
        if not info["has_video"] or info["duration_s"] <= 0.5:
            rec = {
                "family": FAMILY,
                "task_id": task_id,
                "system": system,
                "status": "scored",
                "score": 0.0,
                "rule_version": RULE_VERSION,
                "candidate_sha256": cand_sha,
                "video_path": str(video_path),
                "duration_s": info["duration_s"],
                "music_gate": {"music_ok": False, "fail_reason": "invalid_or_empty_video"},
                "runtime_s": round(time.time() - t0, 2),
                "scored_at": datetime.now(timezone.utc).isoformat(),
            }
            if save_to_scores:
                save_receipt(FAMILY, task_id, system, rec)
            return rec

        # Step 1: Hard Gate (music_ok)
        ref_start, ref_dur, ref_samples = get_ref_audio(task_id, music_path)
        music_gate = check_music_ok(ref_start, ref_dur, ref_samples, video_path, info["duration_s"])
        if not music_gate["music_ok"]:
            rec = {
                "family": FAMILY,
                "task_id": task_id,
                "system": system,
                "status": "scored",
                "score": 0.0,
                "rule_version": RULE_VERSION,
                "manifest_sha256": cand.get("manifest_sha256", ""),
                "candidate_sha256": cand_sha,
                "video_path": str(video_path),
                "duration_s": round(info["duration_s"], 3),
                "music_gate": music_gate,
                "editorial_incidents": [],
                "tech_incidents": [],
                "overall_summary": f"Hard gate failed (original music delivery invalid): {music_gate['fail_reason']}",
                "runtime_s": round(time.time() - t0, 2),
                "scored_at": datetime.now(timezone.utc).isoformat(),
            }
            if save_to_scores:
                save_receipt(FAMILY, task_id, system, rec)
            return rec

        # Step 2: Programmatic Cut, Source-Clip Reuse/Speed, & Dual-Annotator GT Rhythm Audit
        tech_audit = detect_cuts_and_tech(video_path, info["duration_s"])
        clip_audit = check_source_reuse_and_speed(task_id, clips_dir, video_path)
        # Merge visual cuts with source-clip transitions (deduped within 0.45s so dark/dissolve cuts are never missed!)
        merged_cuts = list(tech_audit["cuts"])
        for ct in clip_audit.get("clip_transitions_s", []):
            if not any(abs(ct - vc) <= 0.45 for vc in merged_cuts):
                merged_cuts.append(ct)
        merged_cuts.sort()
        rhythm_audit = audit_rhythm_against_gt(merged_cuts, info["duration_s"], gt_task)

        # Step 3: Encode candidate MP4 WITH audio & send to Gemini 4 Neon
        enc_fps = 3.0 if info["duration_s"] <= 70.0 else 2.0
        mp4_bytes = encode_video_clip(
            video_path,
            fps=enc_fps,
            max_height=360,
            crf=28,
            include_audio=True,
            max_bytes=15 * 1024 * 1024,
        )
        prompt = build_neon_prompt(task_id, instruction, gt_task, rhythm_audit, clip_audit, tech_audit)
        neon_res = call_neon_json(
            [inline_part("video/mp4", mp4_bytes), text_part(prompt)],
            cache_namespace="p06_neon",
            rule_version=RULE_VERSION,
            thinking_level="MEDIUM",
            max_output_tokens=16000,
            temperature=0.0,
            force_refresh=force,
        )
        parsed = neon_res["parsed"]

        # Step 4: Multiplicative Survival Score
        score, ed_incs, tech_incs, tech_ded = compute_p06_score(
            parsed, info["duration_s"], rhythm_audit, clip_audit, tech_audit
        )

        rec = {
            "family": FAMILY,
            "task_id": task_id,
            "system": system,
            "status": "scored",
            "score": score,
            "rule_version": RULE_VERSION,
            "manifest_sha256": cand.get("manifest_sha256", ""),
            "gt_version": gt_all.get("version"),
            "candidate_sha256": cand_sha,
            "video_path": str(video_path),
            "duration_s": round(info["duration_s"], 3),
            "music_gate": music_gate,
            "rhythm_audit": rhythm_audit,
            "clip_audit": clip_audit,
            "tech_audit": tech_audit,
            "matched_style_assessment": parsed.get("matched_style_assessment"),
            "overall_summary": parsed.get("overall_summary"),
            "core_cue_checks": parsed.get("core_cue_checks", []),
            "editorial_incidents": ed_incs,
            "tech_incidents": tech_incs,
            "tech_deduction": tech_ded,
            "neon_cached": bool(neon_res.get("cached")),
            "neon_model": neon_res.get("modelVersion"),
            "runtime_s": round(time.time() - t0, 2),
            "scored_at": datetime.now(timezone.utc).isoformat(),
        }
        if save_to_scores:
            save_receipt(FAMILY, task_id, system, rec)
        return rec

    except Exception as exc:
        rec = {
            "family": FAMILY,
            "task_id": task_id,
            "system": system,
            "status": "error",
            "score": None,
            "rule_version": RULE_VERSION,
            "candidate_sha256": cand_sha,
            "video_path": str(video_path),
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc()[-1500:],
            "runtime_s": round(time.time() - t0, 2),
            "scored_at": datetime.now(timezone.utc).isoformat(),
        }
        if save_to_scores:
            save_receipt(FAMILY, task_id, system, rec)
        return rec


# ==============================================================================
# 6. CLI
# ==============================================================================
def main() -> None:
    p = argparse.ArgumentParser(description="FrontierCutBench P06 Beat-Synced Montage evaluator")
    p.add_argument("--tasks", nargs="*", help="Filter specific task IDs")
    p.add_argument("--systems", nargs="*", help="Filter specific systems")
    p.add_argument("--workers", type=int, default=16, help="Parallel worker count")
    p.add_argument("--force", action="store_true", help="Re-evaluate ignoring cached receipts")
    args = p.parse_args()

    cands = collect_family_candidates(FAMILY)
    if args.tasks:
        tset = set(args.tasks)
        cands = [c for c in cands if c["task_id"] in tset]
    if args.systems:
        sset = set(args.systems)
        cands = [c for c in cands if c["system"] in sset]

    evaluable = [c for c in cands if c["status"] in ("ready", "terminal_zero")]
    print(f"[P06] Launching {len(evaluable)} candidates (workers={args.workers}, force={args.force})", flush=True)

    done = 0
    errors = 0
    print_lock = threading.Lock()

    def _work(item: dict[str, Any]) -> dict[str, Any]:
        nonlocal done, errors
        r = evaluate_one(item, force=args.force, save_to_scores=True)
        with print_lock:
            done += 1
            if r.get("status") == "error":
                errors += 1
                print(f"  [ERR {done:3d}/{len(evaluable)}] {r['task_id']} {r['system']}: {r.get('error')}", flush=True)
            else:
                f1 = (r.get("rhythm_audit") or {}).get("best_style_f1")
                mok = (r.get("music_gate") or {}).get("music_ok")
                print(
                    f"  [{done:3d}/{len(evaluable)}] {r['task_id']} {r['system']:14s} "
                    f"score={r['score']:6.2f} music_ok={mok} bestF1={f1} cached={r.get('neon_cached')}",
                    flush=True,
                )
        return r

    results = run_parallel(
        evaluable,
        _work,
        max_workers=args.workers,
    )
    for item, r, exc in results:
        if exc is not None:
            print(f"  [UNCAUGHT] {item.get('task_id')} {item.get('system')}: {exc}", flush=True)

    summ = summarize_family(FAMILY, write_report=True)
    print("\n=== P06 SUMMARY ===", flush=True)
    print(json.dumps(summ, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
