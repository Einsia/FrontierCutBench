"""P03 (L1 Mixed Fault Restoration) programmatic evaluator for FrontierCutBench.

Formula:
  - For each fault segment f of kind k in gt.json:
      error_reduction(f) = 1 - cur_err(f) / base_err(f)
  - For each fault kind k:
      global_gain[k]     = 1 - sum_{f in k} cur_err(f) / sum_{f in k} base_err(f)
      local_mean_gain[k] = mean_{f in k} error_reduction(f)
      min_gain[k]        = min(global_gain[k], local_mean_gain[k])
  - Weights:
      hard = sum of channels in {"overwrite", "blackout"}
      reversible = total damaged channels - hard
      weight[k] = (0.05 * ch[k] / hard) if k in hard else ((0.95 if hard else 1.0) * ch[k] / reversible)
  - Net gain:
      gain = sum_k min_gain[k] * weight[k]
  - Collateral damage in healthy/undamaged regions:
      regression = max(0, cur_normal_mae - base_normal_mae) * untouched_channels
      normal_regression = regression / sum_k base_err[k]
      collateral = max(0, normal_regression)
  - Audio fidelity:
      12kHz lag-aligned cosine correlation (via PyAV).
      Missing/corrupted/desynced audio -> 0.0.
      Silent input: no audio or silent dummy audio track (RMS^2 < 1e-6) -> 1.0; unwanted audio -> 0.0.
  - Final score:
      score = round2(100 * clamp01(gain) * clamp01(audio_fidelity) / (1.0 + collateral))
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
from pathlib import Path
from statistics import mean
import sys
import time
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import av
import cv2
import numpy as np
from scipy.signal import resample_poly

from frontiercutbench.core.paths import (
    CACHE_DIR,
    REF_V1_DIR,
    REPORTS_DIR,
    collect_family_candidates,
    get_family_tasks,
    read_json,
    resolve_path,
    sha256_file,
    write_json,
)
from frontiercutbench.core.scoring_base import (
    clamp01,
    load_receipt,
    round2,
    save_receipt,
    summarize_family,
)

FAMILY = "P03"
RULE_VERSION = "p03-mvp-mixed-v1"
AUDIO_RATE = 12000
HARD_FAULTS = {"overwrite", "blackout"}

P03_CACHE_DIR = CACHE_DIR / "P03"
BASELINE_CACHE_DIR = P03_CACHE_DIR / "baselines"
MEAS_CACHE_DIR = P03_CACHE_DIR / "measurements"


def mask_for(fault: dict[str, Any], t: float, h: int, w: int) -> np.ndarray:
    """Compute spatial fault mask for a damaged segment at timestamp t."""
    if fault["shape"] == "full":
        return np.ones((h, w), dtype=bool)
    phase = (t - fault["start"]) / (fault["end"] - fault["start"])
    cx = w * (0.50 + 0.18 * math.sin(phase * math.pi * 2))
    cy = h * (0.50 + 0.12 * math.cos(phase * math.pi * 2))
    theta = np.linspace(0, 2 * math.pi, 32, endpoint=False)
    radius = 1.0 + 0.18 * np.sin(5 * theta + phase) + 0.10 * np.cos(3 * theta)
    scale = 0.14 if fault["kind"] == "overwrite" else 0.28
    points = np.stack(
        [cx + scale * w * radius * np.cos(theta), cy + scale * h * radius * np.sin(theta)],
        axis=1,
    ).astype(np.int32)
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask, [points], 1)
    return mask.astype(bool)


def probe_video_av(path: str | Path) -> dict[str, Any]:
    """Probe video & audio stream metadata via PyAV (no external ffprobe needed)."""
    with av.open(str(path)) as cont:
        vs = cont.streams.video[0] if cont.streams.video else None
        as_ = cont.streams.audio[0] if cont.streams.audio else None
        if vs is None:
            raise ValueError(f"No video stream in {path}")
        v_start = float(vs.start_time * vs.time_base) if vs.start_time is not None else 0.0
        a_start = (
            float(as_.start_time * as_.time_base)
            if as_ is not None and as_.start_time is not None
            else (0.0 if as_ is not None else None)
        )
        fps = float(vs.average_rate) if vs.average_rate else (
            float(vs.guessed_rate) if getattr(vs, "guessed_rate", None) else 0.0
        )
        dur = float(cont.duration / av.time_base) if cont.duration else 0.0
        return {
            "width": int(vs.width),
            "height": int(vs.height),
            "fps": fps,
            "frames": int(vs.frames or 0),
            "duration_s": dur,
            "video_start_s": v_start,
            "has_audio": as_ is not None,
            "audio_start_s": a_start,
            "rel_audio_start_samples": (
                round(AUDIO_RATE * (a_start - v_start)) if a_start is not None else None
            ),
        }


def extract_soundtrack_12k(path: str | Path) -> np.ndarray:
    """Decode first audio stream to mono float32 at 12000 Hz using PyAV."""
    with av.open(str(path)) as cont:
        if not cont.streams.audio:
            return np.zeros(0, dtype=np.float32)
        as_ = cont.streams.audio[0]
        resampler = av.AudioResampler(format="fltp", layout="mono", rate=AUDIO_RATE)
        chunks: list[np.ndarray] = []
        for frame in cont.decode(as_):
            for rf in resampler.resample(frame):
                arr = rf.to_ndarray()
                chunks.append(arr[0] if arr.ndim == 2 else arr)
        for rf in resampler.resample(None):
            arr = rf.to_ndarray()
            chunks.append(arr[0] if arr.ndim == 2 else arr)
        if not chunks:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(chunks).astype(np.float32, copy=False)


def compare_audio(a: np.ndarray, b: np.ndarray) -> float:
    """Lag-aligned 12 kHz audio cosine similarity."""
    if abs(len(a) - len(b)) > AUDIO_RATE // 4 or min(len(a), len(b)) < AUDIO_RATE:
        return 0.0
    radius = AUDIO_RATE // 40
    similarity = np.zeros(2 * radius + 1, dtype=np.float64)
    span_end = min(len(a), len(b)) - 4000 - radius
    if span_end > radius:
        for start in np.linspace(radius, span_end, 20).astype(int):
            if start < radius:
                continue
            x = a[start : start + 4000]
            xx = float(np.dot(x, x))
            if xx < 0.004:
                continue
            search = b[start - radius : start + 4000 + radius]
            energy = np.r_[0.0, np.cumsum(search.astype(np.float64) ** 2)]
            denom = np.sqrt(np.maximum(1e-14, (energy[4000:] - energy[:-4000]) * xx))
            similarity += np.correlate(search, x, "valid") / denom
    lag = int(np.argmax(similarity) - radius) if similarity.any() else 0
    a_ds = resample_poly(a[max(0, -lag) :], 1, 3)
    b_ds = resample_poly(b[max(0, lag) :], 1, 3)
    values: list[float] = []
    limit = min(len(a_ds), len(b_ds)) - 4000 + 1
    for start in range(0, limit, 4000):
        x = a_ds[start : start + 4000]
        y = b_ds[start : start + 4000]
        energy = float(np.sum(x * x))
        if energy > 0.004:
            values.append(float(np.sum(x * y) / max(1e-10, math.sqrt(energy * float(np.sum(y * y))))))
    if values:
        return min(1.0, float(np.mean(np.clip(values, 0.0, 1.0))) / 0.985)
    return float(float(np.mean(b_ds * b_ds)) < 1e-6) if len(b_ds) > 0 else 1.0


def load_or_build_ref_audio(
    task_id: str,
    input_path: Path,
    input_sha: str,
) -> tuple[int | None, np.ndarray | None]:
    """Cache reference 12kHz audio waveform to avoid re-decoding per system."""
    BASELINE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    meta_p = BASELINE_CACHE_DIR / f"{task_id}_{input_sha[:16]}_audio.json"
    npy_p = BASELINE_CACHE_DIR / f"{task_id}_{input_sha[:16]}_audio.npy"
    if meta_p.is_file():
        meta = read_json(meta_p)
        rel_start = meta["rel_audio_start_samples"]
        if rel_start is None:
            return None, None
        if npy_p.is_file():
            return rel_start, np.load(npy_p)

    info = probe_video_av(input_path)
    rel_start = info["rel_audio_start_samples"]
    if rel_start is None:
        write_json(meta_p, {"rel_audio_start_samples": None, "input_sha256": input_sha})
        return None, None
    pcm = extract_soundtrack_12k(input_path)
    tmp_npy = npy_p.with_name(npy_p.name + ".tmp.npy")
    np.save(tmp_npy, pcm)
    tmp_npy.replace(npy_p)
    write_json(
        meta_p,
        {
            "rel_audio_start_samples": rel_start,
            "input_sha256": input_sha,
            "samples": int(len(pcm)),
        },
    )
    return rel_start, pcm


def compute_audio_fidelity(
    task_id: str,
    input_path: Path,
    input_sha: str,
    cand_path: Path,
    cand_probe: dict[str, Any],
) -> tuple[float, str]:
    """Compute audio fidelity with explicit reason string."""
    ref_start, ref_pcm = load_or_build_ref_audio(task_id, input_path, input_sha)
    cand_start = cand_probe["rel_audio_start_samples"]

    if ref_start is None:
        # Reference input has NO audio stream.
        if cand_start is None:
            return 1.0, "no_audio_required"
        cand_pcm = extract_soundtrack_12k(cand_path)
        if len(cand_pcm) == 0 or float(np.mean(cand_pcm.astype(np.float64) ** 2)) < 1e-6:
            return 1.0, "silent_dummy_audio_on_silent_input"
        return 0.0, "unwanted_nonsilent_audio_added_to_silent_input"

    # Reference input HAS audio stream.
    if cand_start is None:
        return 0.0, "missing_audio_stream"

    offset = cand_start - ref_start
    if abs(offset) > AUDIO_RATE // 4:
        return 0.0, f"audio_start_offset_exceeded_{offset}_samples"

    cand_pcm = extract_soundtrack_12k(cand_path)
    if offset > 0:
        cand_pcm = np.pad(cand_pcm, (offset, 0))
    elif offset < 0:
        cand_pcm = cand_pcm[-offset:]

    assert ref_pcm is not None
    score = compare_audio(ref_pcm, cand_pcm)
    if abs(len(ref_pcm) - len(cand_pcm)) > AUDIO_RATE // 4:
        return 0.0, f"audio_duration_mismatch_ref={len(ref_pcm)}_cand={len(cand_pcm)}"
    return float(score), "compared_12khz"


def _build_frame_fault_index(gt: dict[str, Any]) -> list[list[dict[str, Any]]]:
    """Precompute active fault list per frame index 0..frames-1."""
    n_frames = int(gt["frames"])
    fps = float(gt["fps"])
    index: list[list[dict[str, Any]]] = [[] for _ in range(n_frames)]
    for f in gt["faults"]:
        sf = int(f["start_frame"]) if "start_frame" in f else max(0, math.ceil(f["start"] * fps))
        ef = int(f["end_frame"]) if "end_frame" in f else min(n_frames, math.ceil(f["end"] * fps))
        for i in range(max(0, sf), min(n_frames, ef)):
            index[i].append(f)
    return index


def _accumulate_frame(
    ref_bgr: np.ndarray,
    cand_bgr: np.ndarray,
    active_faults: list[dict[str, Any]],
    frame_idx: int,
    fps: float,
    h: int,
    w: int,
    fault_err_u8: dict[str, int],
    fault_ch: dict[str, int],
    totals: list[int],  # [affected_err_u8, affected_ch, normal_err_u8, normal_ch]
) -> None:
    """Accumulate uint8 absolute error sums for one frame pair (SIMD-fast, exact)."""
    diff = cv2.absdiff(cand_bgr, ref_bgr)
    total_ch = h * w * 3
    if not active_faults:
        totals[2] += int(diff.sum(dtype=np.uint64))
        totals[3] += total_ch
        return

    if len(active_faults) == 1:
        f = active_faults[0]
        fid = f["id"]
        if f["shape"] == "full":
            s = int(diff.sum(dtype=np.uint64))
            fault_err_u8[fid] += s
            fault_ch[fid] += total_ch
            totals[0] += s
            totals[1] += total_ch
        else:
            mask = mask_for(f, frame_idx / fps, h, w)
            total_s = int(diff.sum(dtype=np.uint64))
            m_s = int(diff[mask].sum(dtype=np.uint64))
            m_ch = int(mask.sum()) * 3
            fault_err_u8[fid] += m_s
            fault_ch[fid] += m_ch
            totals[0] += m_s
            totals[1] += m_ch
            totals[2] += total_s - m_s
            totals[3] += total_ch - m_ch
        return

    # General overlapping-fault path
    union = np.zeros((h, w), dtype=bool)
    t = frame_idx / fps
    for f in active_faults:
        mask = mask_for(f, t, h, w)
        union |= mask
        fault_err_u8[f["id"]] += int(diff[mask].sum(dtype=np.uint64))
        fault_ch[f["id"]] += int(mask.sum()) * 3
    total_s = int(diff.sum(dtype=np.uint64))
    u_s = int(diff[union].sum(dtype=np.uint64))
    u_ch = int(union.sum()) * 3
    totals[0] += u_s
    totals[1] += u_ch
    totals[2] += total_s - u_s
    totals[3] += total_ch - u_ch


def _iter_cand_pts_bgr(cand_path: Path, cand_fps: float, v_start_s: float):
    """Yield (timestamp_s, bgr_ndarray) sequentially from candidate via PyAV."""
    with av.open(str(cand_path)) as cont:
        vs = cont.streams.video[0]
        vs.thread_type = "AUTO"
        tb = float(vs.time_base)
        idx = 0
        for frame in cont.decode(vs):
            if frame.pts is not None:
                t = float(frame.pts) * tb - v_start_s
            else:
                t = idx / max(1e-6, cand_fps)
            idx += 1
            yield t, frame.to_ndarray(format="bgr24")


def measure_video_against_gt(
    gt: dict[str, Any],
    gt_sha: str,
    ref_path: Path,
    cand_path: Path,
    cand_sha: str,
    cand_probe: dict[str, Any],
) -> dict[str, Any]:
    """Measure frame-by-frame MAE in damaged faults and healthy regions vs clean GT."""
    cv2.setNumThreads(1)
    w, h = int(gt["width"]), int(gt["height"])
    fps = float(gt["fps"])
    n_frames = int(gt["frames"])

    frame_faults = _build_frame_fault_index(gt)
    fault_err_u8: dict[str, int] = {f["id"]: 0 for f in gt["faults"]}
    fault_ch: dict[str, int] = {f["id"]: 0 for f in gt["faults"]}
    totals = [0, 0, 0, 0]  # affected_err_u8, affected_ch, normal_err_u8, normal_ch

    exact_geom = (cand_probe["width"] == w and cand_probe["height"] == h)
    exact_fps = abs(cand_probe["fps"] - fps) <= 0.05
    exact_len = (cand_probe["frames"] == n_frames) or (
        cand_probe["frames"] == 0 and abs(cand_probe["duration_s"] - gt["duration"]) <= 0.1
    )

    truncated_frames = 0
    extra_frames = 0
    zero_frame = np.zeros((h, w, 3), dtype=np.uint8)

    if exact_geom and exact_fps and exact_len:
        alignment_mode = "exact_frame"
        cap_ref = cv2.VideoCapture(str(ref_path))
        cap_cand = cv2.VideoCapture(str(cand_path))
        try:
            for i in range(n_frames):
                ok_ref, ref_bgr = cap_ref.read()
                if not ok_ref:
                    raise ValueError(f"Clean reference truncated at frame {i}/{n_frames}")
                ok_cand, cand_bgr = cap_cand.read()
                if not ok_cand:
                    truncated_frames += 1
                    cand_bgr = zero_frame
                _accumulate_frame(
                    ref_bgr, cand_bgr, frame_faults[i], i, fps, h, w,
                    fault_err_u8, fault_ch, totals,
                )
            # Count any extra trailing candidate frames (capped check)
            while extra_frames < 500:
                ok_extra, _ = cap_cand.read()
                if not ok_extra:
                    break
                extra_frames += 1
        finally:
            cap_ref.release()
            cap_cand.release()
    else:
        # Timestamp-aligned resampling + resizing for mismatched resolution/fps/length
        alignment_mode = "pts_resampled"
        interp = cv2.INTER_AREA if (cand_probe["width"] > w or cand_probe["height"] > h) else cv2.INTER_LINEAR
        cap_ref = cv2.VideoCapture(str(ref_path))
        cand_iter = _iter_cand_pts_bgr(cand_path, cand_probe["fps"] or fps, cand_probe["video_start_s"])
        try:
            prev_item = next(cand_iter, None)
            next_item = next(cand_iter, None) if prev_item is not None else None
            if prev_item is None:
                raise ValueError("Candidate video yielded 0 decodable frames")

            for i in range(n_frames):
                ok_ref, ref_bgr = cap_ref.read()
                if not ok_ref:
                    raise ValueError(f"Clean reference truncated at frame {i}/{n_frames}")
                t_ref = i / fps

                while next_item is not None and next_item[0] <= t_ref:
                    prev_item = next_item
                    next_item = next(cand_iter, None)

                # Pick nearest frame by PTS; if beyond candidate end by > 1 frame, treat as truncated
                if next_item is not None:
                    chosen_t, chosen_bgr = (
                        prev_item
                        if abs(t_ref - prev_item[0]) <= abs(next_item[0] - t_ref)
                        else next_item
                    )
                else:
                    chosen_t, chosen_bgr = prev_item

                if t_ref - chosen_t > (1.5 / fps):
                    truncated_frames += 1
                    cand_bgr = zero_frame
                else:
                    if chosen_bgr.shape[1] != w or chosen_bgr.shape[0] != h:
                        cand_bgr = cv2.resize(chosen_bgr, (w, h), interpolation=interp)
                    else:
                        cand_bgr = chosen_bgr

                _accumulate_frame(
                    ref_bgr, cand_bgr, frame_faults[i], i, fps, h, w,
                    fault_err_u8, fault_ch, totals,
                )
        finally:
            cap_ref.release()

    if totals[1] <= 0 or totals[3] <= 0:
        raise ValueError("Empty scored affected or normal region")

    faults_out = {
        fid: {
            "absolute_error_sum": fault_err_u8[fid] / 255.0,
            "channels": fault_ch[fid],
        }
        for fid in fault_err_u8
    }
    affected_mae = (totals[0] / 255.0) / totals[1]
    normal_mae = (totals[2] / 255.0) / totals[3]

    return {
        "schema": "frontiercutbench.restoration.result.v1",
        "rule_version": RULE_VERSION,
        "frames": n_frames,
        "alignment_mode": alignment_mode,
        "truncated_frames": truncated_frames,
        "extra_frames": extra_frames,
        "candidate_meta": {
            "width": cand_probe["width"],
            "height": cand_probe["height"],
            "fps": round(cand_probe["fps"], 4),
            "frames": cand_probe["frames"],
            "duration_s": round(cand_probe["duration_s"], 4),
            "has_audio": cand_probe["has_audio"],
        },
        "metrics": {
            "affected_mae": affected_mae,
            "normal_mae": normal_mae,
        },
        "faults": faults_out,
        "candidate_sha256": cand_sha,
        "gt_sha256": gt_sha,
    }


def load_or_build_baseline(task_id: str, gt_path: Path, gt: dict[str, Any], gt_sha: str) -> dict[str, Any]:
    """Compute and cache damaged.mp4 baseline measurement once per task."""
    BASELINE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_p = BASELINE_CACHE_DIR / f"{task_id}_{gt_sha[:16]}_baseline.json"
    if cache_p.is_file():
        cached = read_json(cache_p)
        if cached.get("candidate_sha256") == gt["input_sha256"] and cached.get("gt_sha256") == gt_sha:
            return cached

    ref_path = resolve_path(gt["reference"])
    inp_path = resolve_path(gt["input"])
    if sha256_file(ref_path) != gt["reference_sha256"]:
        raise ValueError(f"{task_id}: clean reference SHA mismatch")
    if sha256_file(inp_path) != gt["input_sha256"]:
        raise ValueError(f"{task_id}: damaged input SHA mismatch")

    inp_probe = probe_video_av(inp_path)
    base = measure_video_against_gt(gt, gt_sha, ref_path, inp_path, gt["input_sha256"], inp_probe)
    write_json(cache_p, base)
    return base


def compute_mvp_p03_score(
    gt: dict[str, Any],
    base: dict[str, Any],
    cur: dict[str, Any],
    audio_fid: float,
) -> tuple[float, dict[str, Any]]:
    """Compute P03 mixed fault restoration score and factor breakdown."""
    counts: dict[str, int] = defaultdict(int)
    damaged: dict[str, float] = defaultdict(float)
    repaired: dict[str, float] = defaultdict(float)
    segments: list[dict[str, Any]] = []

    for fault in gt["faults"]:
        fid = fault["id"]
        kind = fault["kind"]
        old = base["faults"][fid]
        new = cur["faults"][fid]
        a = float(old["absolute_error_sum"])
        b = float(new["absolute_error_sum"])
        if a <= 0.0 or old["channels"] != new["channels"]:
            raise ValueError(f"Invalid measurable damage for {fid}: a={a}, ch={old['channels']}/{new['channels']}")
        counts[kind] += int(old["channels"])
        damaged[kind] += a
        repaired[kind] += b
        segments.append(
            {
                "id": fid,
                "kind": kind,
                "shape": fault["shape"],
                "start": round(float(fault["start"]), 3),
                "end": round(float(fault["end"]), 3),
                "base_error_sum": round(a, 3),
                "cand_error_sum": round(b, 3),
                "error_reduction": 1.0 - b / a,
            }
        )

    hard = sum(n for k, n in counts.items() if k in HARD_FAULTS)
    reversible = sum(counts.values()) - hard
    if reversible <= 0:
        raise ValueError("No repairable fault channels in GT")

    weights = {
        k: ((0.05 * n / hard) if k in HARD_FAULTS else ((0.95 if hard else 1.0) * n / reversible))
        for k, n in counts.items()
    }

    gain_by_fault = {k: 1.0 - repaired[k] / damaged[k] for k in counts}
    local_mean_gain = {
        k: mean(s["error_reduction"] for s in segments if s["kind"] == k)
        for k in weights
    }
    min_gain_by_fault = {k: min(gain_by_fault[k], local_mean_gain[k]) for k in weights}
    gain = sum(min_gain_by_fault[k] * weights[k] for k in weights)

    affected_ch = sum(counts.values())
    untouched_ch = int(gt["width"]) * int(gt["height"]) * int(gt["frames"]) * 3 - affected_ch
    regression = max(0.0, cur["metrics"]["normal_mae"] - base["metrics"]["normal_mae"]) * untouched_ch
    normal_regression = regression / sum(damaged.values())
    collateral = max(0.0, normal_regression)

    raw_score = 100.0 * clamp01(gain) * clamp01(audio_fid) / (1.0 + collateral)
    final_score = round2(raw_score)

    factors = {
        "gain": gain,
        "collateral": collateral,
        "normal_regression": normal_regression,
        "audio_fidelity": audio_fid,
        "damage_weights": weights,
        "gain_by_fault": gain_by_fault,
        "local_mean_gain": local_mean_gain,
        "min_gain_by_fault": min_gain_by_fault,
        "base_affected_mae": base["metrics"]["affected_mae"],
        "cand_affected_mae": cur["metrics"]["affected_mae"],
        "base_normal_mae": base["metrics"]["normal_mae"],
        "cand_normal_mae": cur["metrics"]["normal_mae"],
        "segments": segments,
    }
    return final_score, factors


def evaluate_slot(
    slot: dict[str, Any],
    *,
    save_to_scores: bool = True,
    force: bool = False,
) -> dict[str, Any]:
    """Evaluate a single (task_id, system) slot and return its receipt."""
    t0 = time.time()
    tid = slot["task_id"]
    sys_id = slot["system"]
    status = slot["status"]

    if status == "terminal_zero":
        rec = {
            "family": FAMILY,
            "task_id": tid,
            "system": sys_id,
            "rule_version": RULE_VERSION,
            "status": "terminal_zero",
            "score": 0.0,
            "candidate_sha256": slot.get("candidate_sha256"),
            "manifest_sha256": slot.get("manifest_sha256", ""),
            "reason": "terminal_zero_refusal",
            "elapsed_s": round(time.time() - t0, 3),
        }
        if save_to_scores:
            save_receipt(FAMILY, tid, sys_id, rec)
        return rec

    if status != "ready":
        return {
            "family": FAMILY,
            "task_id": tid,
            "system": sys_id,
            "rule_version": RULE_VERSION,
            "status": status,
            "score": None,
            "candidate_sha256": slot.get("candidate_sha256"),
            "manifest_sha256": slot.get("manifest_sha256", ""),
            "reason": f"candidate_status_{status}",
            "elapsed_s": round(time.time() - t0, 3),
        }

    cand_sha = slot.get("candidate_sha256")
    if save_to_scores and not force:
        existing = load_receipt(FAMILY, tid, sys_id)
        if (
            existing
            and existing.get("status") == "scored"
            and existing.get("candidate_sha256") == cand_sha
            and existing.get("rule_version") == RULE_VERSION
        ):
            return existing

    try:
        gt_path = REF_V1_DIR / tid / "gt.json"
        gt = read_json(gt_path)
        gt_sha = sha256_file(gt_path)
        ref_path = resolve_path(gt["reference"])
        inp_path = resolve_path(gt["input"])
        cand_path = Path(slot["video_path"])

        if not cand_sha:
            cand_sha = sha256_file(cand_path)

        base = load_or_build_baseline(tid, gt_path, gt, gt_sha)

        # Measurement cache keyed by (task_id, candidate_sha256, gt_sha256, rule_version)
        MEAS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        meas_p = MEAS_CACHE_DIR / f"{tid}_{cand_sha[:16]}_{gt_sha[:8]}.json"
        cached_meas = None
        if meas_p.is_file() and not force:
            cm = read_json(meas_p)
            if (
                cm.get("candidate_sha256") == cand_sha
                and cm.get("gt_sha256") == gt_sha
                and cm.get("rule_version") == RULE_VERSION
                and "audio_fidelity" in cm
            ):
                cached_meas = cm

        if cached_meas is not None:
            cur = cached_meas["video"]
            audio_fid = float(cached_meas["audio_fidelity"])
            audio_note = cached_meas.get("audio_note", "cached")
        else:
            cand_probe = probe_video_av(cand_path)
            cur = measure_video_against_gt(gt, gt_sha, ref_path, cand_path, cand_sha, cand_probe)
            audio_fid, audio_note = compute_audio_fidelity(
                tid, inp_path, gt["input_sha256"], cand_path, cand_probe
            )
            write_json(
                meas_p,
                {
                    "task_id": tid,
                    "rule_version": RULE_VERSION,
                    "candidate_sha256": cand_sha,
                    "gt_sha256": gt_sha,
                    "video": cur,
                    "audio_fidelity": audio_fid,
                    "audio_note": audio_note,
                },
            )

        score, factors = compute_mvp_p03_score(gt, base, cur, audio_fid)

        rec = {
            "family": FAMILY,
            "task_id": tid,
            "system": sys_id,
            "rule_version": RULE_VERSION,
            "status": "scored",
            "score": score,
            "candidate_sha256": cand_sha,
            "manifest_sha256": slot.get("manifest_sha256", ""),
            "gt_sha256": gt_sha,
            "alignment_mode": cur["alignment_mode"],
            "truncated_frames": cur["truncated_frames"],
            "extra_frames": cur["extra_frames"],
            "candidate_meta": cur["candidate_meta"],
            "audio_note": audio_note,
            "factors": factors,
            "elapsed_s": round(time.time() - t0, 3),
        }
        if save_to_scores:
            save_receipt(FAMILY, tid, sys_id, rec)
        return rec
    except Exception as exc:
        rec = {
            "family": FAMILY,
            "task_id": tid,
            "system": sys_id,
            "rule_version": RULE_VERSION,
            "status": "error",
            "score": None,
            "candidate_sha256": cand_sha,
            "manifest_sha256": slot.get("manifest_sha256", ""),
            "error": f"{type(exc).__name__}: {exc}",
            "elapsed_s": round(time.time() - t0, 3),
        }
        if save_to_scores:
            save_receipt(FAMILY, tid, sys_id, rec)
        return rec


evaluate_candidate = evaluate_slot


def _read_frame_at_index(path: Path, frame_idx: int, target_wh: tuple[int, int]) -> np.ndarray:
    """Seek and read a single frame via OpenCV, resized to target_wh if needed."""
    cap = cv2.VideoCapture(str(path))
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, frame_idx))
        ok, bgr = cap.read()
        if not ok or bgr is None:
            return np.zeros((target_wh[1], target_wh[0], 3), dtype=np.uint8)
        if (bgr.shape[1], bgr.shape[0]) != target_wh:
            bgr = cv2.resize(bgr, target_wh, interpolation=cv2.INTER_AREA)
        return bgr
    finally:
        cap.release()


def generate_comparison_sheet(
    task_id: str,
    system: str,
    video_path: Path,
    receipt: dict[str, Any],
    out_path: Path,
    tile_w: int = 416,
) -> Path:
    """Create 3-column (Damaged Input | Clean GT | Candidate) visual verification sheet.

    Rows cover diverse damaged fault midpoints + 1 healthy normal segment midpoint.
    """
    gt = read_json(REF_V1_DIR / task_id / "gt.json")
    ref_path = resolve_path(gt["reference"])
    inp_path = resolve_path(gt["input"])
    w, h = int(gt["width"]), int(gt["height"])
    fps = float(gt["fps"])
    tile_h = round(h * tile_w / w)

    # Pick up to 5 diverse fault kinds (1 per kind) + 1 healthy normal midpoint
    faults = gt["faults"]
    chosen_rows: list[tuple[str, int, str]] = []
    seen_kinds: set[str] = set()
    seg_map = {s["id"]: s for s in receipt["factors"]["segments"]}
    for f in faults:
        if f["kind"] not in seen_kinds and len(chosen_rows) < 5:
            seen_kinds.add(f["kind"])
            mid = (int(f["start_frame"]) + int(f["end_frame"])) // 2
            red = seg_map[f["id"]]["error_reduction"]
            chosen_rows.append((f"{f['id']} {f['kind']} (red={red:+.2f})", mid, f"t={mid/fps:.1f}s"))

    # Healthy midpoint between fault 0 and fault 1
    if len(faults) >= 2:
        norm_mid = (int(faults[0]["end_frame"]) + int(faults[1]["start_frame"])) // 2
    else:
        norm_mid = min(int(gt["frames"]) - 1, 24)
    chosen_rows.append(
        (
            f"HEALTHY normal_reg={receipt['factors']['normal_regression']:.3f}",
            norm_mid,
            f"t={norm_mid/fps:.1f}s",
        )
    )

    # Build canvas with header banner
    banner_h = 44
    canvas = np.full((banner_h + len(chosen_rows) * tile_h, tile_w * 3, 3), 20, dtype=np.uint8)
    header = (
        f"{task_id} | {system} | score={receipt['score']:.2f} "
        f"(gain={receipt['factors']['gain']:.3f}, collat={receipt['factors']['collateral']:.3f}, "
        f"aud={receipt['factors']['audio_fidelity']:.2f})"
    )
    cv2.putText(canvas, header, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)

    col_titles = ("DAMAGED INPUT", "CLEAN GT", "CANDIDATE")
    for r_idx, (label, fidx, t_str) in enumerate(chosen_rows):
        y0 = banner_h + r_idx * tile_h
        imgs = [
            _read_frame_at_index(inp_path, fidx, (w, h)),
            _read_frame_at_index(ref_path, fidx, (w, h)),
            _read_frame_at_index(video_path, fidx, (w, h)),
        ]
        for c_idx, img in enumerate(imgs):
            tile = cv2.resize(img, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
            x0 = c_idx * tile_w
            canvas[y0 : y0 + tile_h, x0 : x0 + tile_w] = tile
            cv2.rectangle(canvas, (x0, y0), (x0 + tile_w, y0 + 26), (0, 0, 0), -1)
            txt = f"{col_titles[c_idx]} | {t_str}" if c_idx > 0 else f"{label} | {t_str}"
            cv2.putText(
                canvas, txt, (x0 + 6, y0 + 19),
                cv2.FONT_HERSHEY_SIMPLEX, 0.46, (0, 255, 255) if c_idx == 0 else (220, 220, 220),
                1, cv2.LINE_AA,
            )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)
    return out_path


def _prebuild_one_baseline(tid: str) -> tuple[str, float]:
    """Worker-picklable baseline + ref-audio prebuilder for one task."""
    t0 = time.time()
    gt_path = REF_V1_DIR / tid / "gt.json"
    gt = read_json(gt_path)
    gt_sha = sha256_file(gt_path)
    load_or_build_baseline(tid, gt_path, gt, gt_sha)
    inp_path = resolve_path(gt["input"])
    load_or_build_ref_audio(tid, inp_path, gt["input_sha256"])
    return tid, time.time() - t0


def _prebuild_baselines(task_ids: list[str], workers: int) -> None:
    """Build baseline cache in parallel once per task before scoring candidates."""
    unique_tids = sorted(set(task_ids))
    with ProcessPoolExecutor(max_workers=min(workers, len(unique_tids))) as pool:
        futs = [pool.submit(_prebuild_one_baseline, tid) for tid in unique_tids]
        for fut in as_completed(futs):
            tid, dt = fut.result()
            print(f"[baseline] {tid} ready ({dt:.1f}s)", flush=True)


def run_batch(
    slots: list[dict[str, Any]],
    *,
    workers: int,
    save_to_scores: bool,
    force: bool,
) -> list[dict[str, Any]]:
    """Run P03 evaluation across slots in parallel."""
    ready_tids = sorted({s["task_id"] for s in slots if s["status"] == "ready"})
    if ready_tids:
        _prebuild_baselines(ready_tids, workers=workers)

    results: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futs = {
            pool.submit(evaluate_slot, s, save_to_scores=save_to_scores, force=force): s
            for s in slots
        }
        for fut in as_completed(futs):
            rec = fut.result()
            results.append(rec)
            s_str = f"{rec['score']:6.2f}" if rec["score"] is not None else "  None"
            extra = ""
            if rec["status"] == "scored":
                f = rec["factors"]
                extra = (
                    f" gain={f['gain']:+.3f} collat={f['collateral']:.3f} "
                    f"aud={f['audio_fidelity']:.2f} mode={rec['alignment_mode']}"
                )
            elif rec["status"] == "error":
                extra = f" ERR={rec.get('error')}"
            print(
                f"[{rec['task_id']}] {rec['system']:14s} -> {rec['status']:13s} "
                f"score={s_str}{extra} ({rec['elapsed_s']:.1f}s)",
                flush=True,
            )

    results.sort(key=lambda r: (r["task_id"], r["system"]))
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description="FrontierCutBench P03 Mixed Fault Restoration Evaluator")
    ap.add_argument("--mode", choices=["run", "summary"], default="run")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--tasks", nargs="+", default=None)
    ap.add_argument("--systems", nargs="+", default=None)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if args.mode == "summary":
        summary = summarize_family(FAMILY, write_report=True)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    tasks = args.tasks or get_family_tasks(FAMILY)
    slots = collect_family_candidates(FAMILY, task_ids=tasks, systems=args.systems)
    active_slots = [s for s in slots if s["status"] in ("ready", "terminal_zero")]
    print(
        f"Running P03 full evaluation: {len(active_slots)} active slots "
        f"(out of {len(slots)} total) with {args.workers} workers",
        flush=True,
    )
    t0 = time.time()
    run_batch(active_slots, workers=args.workers, save_to_scores=True, force=args.force)
    summary = summarize_family(FAMILY, write_report=True)
    summary["elapsed_s"] = round(time.time() - t0, 2)
    write_json(REPORTS_DIR / f"{FAMILY}_summary.json", summary)
    print("\n=== P03 Run Summary ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
