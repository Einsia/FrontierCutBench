"""Unified L1 Event Extraction (P01) evaluation engine for FrontierCutBench.

Scoring rubric:
  - For each target event e in events.json (total N in denominator):
      3 phases: setup [start_s, action_s], action [action_s, mid], outcome [mid, end_s]
      coverage(e) = min(setup_cov, action_cov, outcome_cov) on best single linear block
      credit(e)   = 0 if missing else coverage(e) ** 2
  - focus_fraction = union_useful_seconds(best blocks within [start_s-0.6, end_s+0.8]) / duration_s
    (duplicates of the same event cannot cover missing events and inflate duration_s)
  - original_audio_fraction = decoy-checked fraction of aligned moments preserving source audio
  - score = 100 * mean(credits) * (focus_fraction ** 1.5) * original_audio_fraction

Alignment uses a fast, deterministic 4-stage multimodal pipeline:
  1. Visual unique-match frame alignment (4 fps, 32x18 normalized grayscale) + temporal stability
  2. Linear visual bridging between verified same-offset anchors
  3. Audio log-spectrogram + fine waveform disambiguation with visual confirmation (>=0.78)
     (solves static-camera lectures, oscilloscopes, cooking tables, stage ceremonies)
  4. Second linear visual bridge across newly anchored static-camera spans
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
from pathlib import Path
from statistics import mean, median
import subprocess
import sys
import time
from typing import Any

import numpy as np
from scipy.signal import correlate

# Ensure repository root is importable
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from frontiercutbench.core.media_utils import FFMPEG_BIN, ffprobe_info
from frontiercutbench.core.paths import (
    CACHE_DIR,
    REF_V1_DIR,
    collect_family_candidates,
    get_family_tasks,
    get_task_packet_dir,
    load_contract,
    sha256_file,
)
from frontiercutbench.core.scoring_base import clamp01, load_receipt, round2, save_receipt, summarize_family

RULE_VERSION = "p01-v1.0-mvp-aligned"
FPS = 4
AUDIO_RATE = 4000
FRAME_W = 32
FRAME_H = 18
SPEC_BANDS = 24
SPEC_CONTEXT = 5  # 5 frames at 4 fps = 1.25s audio fingerprint context

SOURCE_CACHE_DIR = CACHE_DIR / "p01_sources"


def _ffmpeg_raw(path: str | Path, args: list[str]) -> bytes:
    cmd = [
        FFMPEG_BIN,
        "-nostdin",
        "-v",
        "error",
        "-filter_threads",
        "1",
        "-threads",
        "2",
        "-i",
        str(path),
        *args,
    ]
    return subprocess.check_output(cmd)


def extract_visual_features(path: str | Path) -> np.ndarray:
    """Extract L2-normalized mean-subtracted 32x18 grayscale frames at FPS=4."""
    vf = (
        f"fps={FPS},"
        f"scale={FRAME_W}:{FRAME_H}:force_original_aspect_ratio=decrease,"
        f"pad={FRAME_W}:{FRAME_H}:(ow-iw)/2:(oh-ih)/2,"
        "format=gray"
    )
    raw = _ffmpeg_raw(path, ["-map", "0:v:0", "-an", "-vf", vf, "-pix_fmt", "gray", "-f", "rawvideo", "-"])
    n_pix = FRAME_W * FRAME_H
    n_frames = len(raw) // n_pix
    if n_frames == 0:
        return np.zeros((0, n_pix), dtype=np.float32)
    f = np.frombuffer(raw[: n_frames * n_pix], dtype=np.uint8).astype(np.float32).reshape(n_frames, n_pix)
    f -= f.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(f, axis=1, keepdims=True)
    return f / np.maximum(1.0, norms)


def extract_audio_4k(path: str | Path) -> np.ndarray | None:
    """Extract mono 4000 Hz float32 PCM waveform, or None if missing/failed."""
    try:
        raw = _ffmpeg_raw(path, ["-map", "0:a:0", "-vn", "-ac", "1", "-ar", str(AUDIO_RATE), "-f", "f32le", "-"])
    except subprocess.CalledProcessError:
        return None
    if not raw:
        return None
    return np.frombuffer(raw, dtype=np.float32).copy()


def compute_audio_spectrogram(audio: np.ndarray | None, n_frames: int) -> np.ndarray:
    """Compute per-frame (FPS=4) normalized log-band spectrogram aligned with visual frames."""
    if audio is None or len(audio) < AUDIO_RATE // 2 or n_frames == 0:
        return np.zeros((n_frames, SPEC_BANDS), dtype=np.float32)

    hop = AUDIO_RATE // FPS  # 1000 samples = 0.25s
    win_len = AUDIO_RATE // 2  # 2000 samples = 0.50s
    half = win_len // 2

    # Pad audio so frame i is centered at sample i * hop
    padded = np.pad(audio.astype(np.float32), (half, half + hop * 2), mode="constant")
    starts = np.arange(n_frames, dtype=np.int64) * hop
    # Clamp if video is slightly longer than audio
    max_start = max(0, len(padded) - win_len)
    starts = np.minimum(starts, max_start)

    # Vectorized framing via stride_tricks
    stride = padded.strides[0]
    frames = np.lib.stride_tricks.as_strided(
        padded,
        shape=(len(padded) - win_len + 1, win_len),
        strides=(stride, stride),
    )[starts]
    window = np.hanning(win_len).astype(np.float32)
    spec = np.abs(np.fft.rfft(frames * window, axis=1)) ** 2  # (n_frames, win_len//2 + 1)

    # 24 log-spaced frequency bands from ~80 Hz to ~1900 Hz
    freqs = np.fft.rfftfreq(win_len, d=1.0 / AUDIO_RATE)
    edges = np.geomspace(80.0, 1900.0, SPEC_BANDS + 1)
    bands = np.zeros((n_frames, SPEC_BANDS), dtype=np.float32)
    for b in range(SPEC_BANDS):
        mask = (freqs >= edges[b]) & (freqs < edges[b + 1])
        if np.any(mask):
            bands[:, b] = np.log1p(spec[:, mask].mean(axis=1) * 100.0)

    # Zero-mean and L2-normalize per frame
    bands -= bands.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(bands, axis=1, keepdims=True)
    valid = norms[:, 0] > 1e-4
    bands[valid] /= norms[valid]
    bands[~valid] = 0.0
    return bands


def stack_spec_context(spec: np.ndarray, ctx: int = SPEC_CONTEXT) -> np.ndarray:
    """Stack `ctx` consecutive spectrogram frames into a contextual audio fingerprint."""
    n = len(spec)
    if n == 0:
        return np.zeros((0, SPEC_BANDS * ctx), dtype=np.float32)
    half = ctx // 2
    padded = np.pad(spec, ((half, half), (0, 0)), mode="constant")
    out = np.concatenate([padded[k : k + n] for k in range(ctx)], axis=1)
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    valid = norms[:, 0] > 1e-4
    out[valid] /= norms[valid]
    out[~valid] = 0.0
    return out


def load_or_build_source_cache(task_id: str) -> tuple[dict[str, Any], np.ndarray, np.ndarray | None, np.ndarray]:
    """Load events.json and cached source visual/audio features (builds cache once per task)."""
    ev_path = REF_V1_DIR / task_id / "events.json"
    events_data = json.loads(ev_path.read_text(encoding="utf-8"))
    src_path = get_task_packet_dir(task_id) / "Input/source.mp4"
    expected_sha = events_data["input_sha256"]

    SOURCE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = SOURCE_CACHE_DIR / f"{task_id}_{expected_sha[:12]}.npz"

    if cache_file.is_file():
        z = np.load(cache_file, allow_pickle=False)
        vis = z["vis"]
        audio = z["audio"] if z["has_audio"].item() else None
        spec_ctx = z["spec_ctx"]
        return events_data, vis, audio, spec_ctx

    actual_sha = sha256_file(src_path)
    if actual_sha != expected_sha:
        raise RuntimeError(f"Source SHA mismatch for {task_id}: expected {expected_sha}, got {actual_sha}")

    vis = extract_visual_features(src_path)
    audio = extract_audio_4k(src_path)
    spec = compute_audio_spectrogram(audio, len(vis))
    spec_ctx = stack_spec_context(spec)

    # Atomic write via temporary file (avoid np.savez adding .npz twice)
    tmp_file = cache_file.with_name(cache_file.stem + ".tmp.npz")
    np.savez(
        tmp_file,
        vis=vis,
        audio=audio if audio is not None else np.zeros(0, dtype=np.float32),
        has_audio=np.array(audio is not None),
        spec_ctx=spec_ctx,
    )
    tmp_file.replace(cache_file)
    return events_data, vis, audio, spec_ctx


def _peak_ncc(pattern: np.ndarray, signal: np.ndarray) -> float | None:
    """Maximum normalized cross-correlation of `pattern` inside `signal`."""
    if len(pattern) == 0 or len(signal) < len(pattern):
        return None
    x = pattern.astype(np.float64)
    x = x - x.mean()
    x_energy = float(x @ x)
    if x_energy / len(x) < 6e-6:
        return None
    y = signal.astype(np.float64)
    z = correlate(y, x, mode="valid", method="fft")
    n = len(x)
    power = np.cumsum(np.r_[0.0, y * y])
    sums = np.cumsum(np.r_[0.0, y])
    y_var = power[n:] - power[:-n] - ((sums[n:] - sums[:-n]) ** 2) / n
    denom = np.sqrt(np.maximum(1e-18, x_energy * np.maximum(0.0, y_var)))
    return float(np.max(z / denom))


def _stage1_visual_unique(ref: np.ndarray, cut: np.ndarray) -> dict[int, tuple[int, float, str]]:
    """Stage 1: Unique visual frame match + local temporal stability."""
    raw: list[tuple[int, int, float]] = []
    n_cut = len(cut)
    n_ref = len(ref)
    if n_cut == 0 or n_ref == 0:
        return {}

    for lo in range(0, n_cut, 128):
        block = cut[lo : lo + 128] @ ref.T
        for n, sims in enumerate(block, lo):
            pos = int(np.argmax(sims))
            best = float(sims[pos])
            if best < 0.92:
                continue
            check = sims.copy()
            check[max(0, pos - 6) : min(n_ref, pos + 7)] = -1.0
            other = float(check.max())
            if (best - other >= 0.025) or (best >= 0.985 and other < 0.975):
                raw.append((n, pos, best))

    anchors: dict[int, tuple[int, float, str]] = {}
    for idx, (c, v, q) in enumerate(raw):
        neighbors = raw[max(0, idx - 3) : idx] + raw[idx + 1 : idx + 4]
        if any(abs(c - a) <= 5 and abs((v - b) - (c - a)) <= 1 for a, b, _ in neighbors):
            anchors[c] = (v, q, "visual_unique")
    return anchors


def _linear_bridge(
    ref: np.ndarray,
    cut: np.ndarray,
    anchors: dict[int, tuple[int, float, str]],
    *,
    max_gap: int = 32,
    min_sim: float = 0.88,
    label: str = "visual_bridge",
) -> dict[int, tuple[int, float, str]]:
    """Bridge interior frames between consecutive verified anchors on the same linear diagonal."""
    if len(anchors) < 2:
        return dict(anchors)
    n_ref = len(ref)
    out = dict(anchors)
    keys = sorted(anchors.keys())
    for k1, k2 in zip(keys[:-1], keys[1:]):
        dc = k2 - k1
        if dc <= 1 or dc > max_gap:
            continue
        j1 = anchors[k1][0]
        j2 = anchors[k2][0]
        ds = j2 - j1
        if abs(ds - dc) > 2:
            continue
        # Fill intermediate candidate frames along the verified linear ramp
        for i in range(k1 + 1, k2):
            if i in out:
                continue
            j_exp = int(round(j1 + (i - k1) * (ds / dc)))
            best_j = None
            best_q = -1.0
            for dj in (-1, 0, 1):
                jj = j_exp + dj
                if 0 <= jj < n_ref:
                    q = float(cut[i] @ ref[jj])
                    if q > best_q:
                        best_q = q
                        best_j = jj
            if best_j is not None and best_q >= min_sim:
                out[i] = (best_j, best_q, label)
    return out


def _stage3_audio_visual_disambiguate(
    ref: np.ndarray,
    cut: np.ndarray,
    ref_audio: np.ndarray | None,
    cut_audio: np.ndarray | None,
    ref_spec_ctx: np.ndarray,
    cut_spec_ctx: np.ndarray,
    anchors: dict[int, tuple[int, float, str]],
) -> dict[int, tuple[int, float, str]]:
    """Stage 3: Disambiguate static/ambiguous unmatched frames using audio + visual confirmation."""
    if ref_audio is None or cut_audio is None or len(ref_audio) < AUDIO_RATE or len(cut_audio) < AUDIO_RATE:
        return anchors

    n_cut = len(cut)
    n_ref = len(ref)
    # Query at 2 Hz (even frames) for unmatched positions
    query_idxs = [i for i in range(0, n_cut, 2) if i not in anchors]
    if not query_idxs:
        return anchors

    gained: dict[int, tuple[int, float, float]] = {}  # i -> (j, visual_sim, audio_corr)
    q_arr = np.array(query_idxs, dtype=np.int64)

    for b_lo in range(0, len(q_arr), 64):
        batch_i = q_arr[b_lo : b_lo + 64]
        vis_sims = cut[batch_i] @ ref.T
        spec_sims = cut_spec_ctx[batch_i] @ ref_spec_ctx.T

        for row_idx, i in enumerate(batch_i):
            i_int = int(i)
            mid = round(i_int / FPS * AUDIO_RATE)
            lo_a = mid - AUDIO_RATE // 4
            hi_a = mid + AUDIO_RATE // 4
            if lo_a < 0 or hi_a > len(cut_audio):
                continue
            item = cut_audio[lo_a:hi_a]
            if float(np.mean(item.astype(np.float64) ** 2)) < 6e-6:
                continue

            v_row = vis_sims[row_idx].copy()
            s_row = spec_sims[row_idx].copy()
            cand_js: list[int] = []

            # Top 12 global audio-spectrogram candidates (NMS ±4 frames = ±1s)
            for _ in range(12):
                j = int(np.argmax(s_row))
                if s_row[j] <= 0.15:
                    break
                cand_js.append(j)
                s_row[max(0, j - 4) : min(n_ref, j + 5)] = -1.0

            # Top 14 visual candidates (NMS ±3 frames)
            for _ in range(14):
                j = int(np.argmax(v_row))
                if v_row[j] < 0.88:
                    break
                cand_js.append(j)
                v_row[max(0, j - 3) : min(n_ref, j + 4)] = -1.0

            # Deduplicate nearby source indices
            dedup_js: list[int] = []
            for j in cand_js:
                if all(abs(j - prev) > 2 for prev in dedup_js):
                    dedup_js.append(j)

            scored: list[tuple[float, int, float]] = []
            orig_v_row = vis_sims[row_idx]
            for j in dedup_js:
                # Require visual compatibility so black/replaced video cannot earn visual credit via audio
                v_sim = float(np.max(orig_v_row[max(0, j - 1) : min(n_ref, j + 2)]))
                if v_sim < 0.78:
                    continue
                at = round(j / FPS * AUDIO_RATE)
                a0 = at - round(0.45 * AUDIO_RATE)
                a1 = at + round(0.45 * AUDIO_RATE)
                if a0 < 0 or a1 > len(ref_audio):
                    continue
                corr = _peak_ncc(item, ref_audio[a0:a1])
                if corr is not None and corr >= 0.55:
                    scored.append((corr, j, v_sim))

            if not scored:
                continue
            scored.sort(reverse=True)
            best_a, best_j, best_v = scored[0]
            second_a = scored[1][0] if len(scored) > 1 else 0.0

            # Decoy check against distant source locations if only 1 candidate survived
            if best_a >= 0.60 and (best_a - second_a >= 0.10 or best_a >= 2.5 * max(0.12, second_a)):
                # Verify against 2 distant decoys to guard against repetitive music/buzz
                at = round(best_j / FPS * AUDIO_RATE)
                decoy = second_a
                for off_s in (35, -35, 90):
                    d0 = at + off_s * AUDIO_RATE - round(0.45 * AUDIO_RATE)
                    d1 = d0 + round(0.90 * AUDIO_RATE)
                    if 0 <= d0 and d1 <= len(ref_audio):
                        dc = _peak_ncc(item, ref_audio[d0:d1])
                        if dc is not None:
                            decoy = max(decoy, dc)
                if best_a >= 0.58 and (best_a >= 2.5 * decoy or (best_a >= 0.80 and best_a - decoy >= 0.12)):
                    gained[i_int] = (best_j, best_v, best_a)

    # Temporal stability filter: require at least one consistent neighbor in anchors or gained
    out = dict(anchors)
    for i, (j, v_sim, a_corr) in gained.items():
        consistent = False
        for shift in (-6, -4, -2, 2, 4, 6):
            nb = anchors.get(i + shift)
            if nb is not None and abs((nb[0] - j) - shift) <= 2:
                consistent = True
                break
            gb = gained.get(i + shift)
            if gb is not None and abs((gb[0] - j) - shift) <= 2:
                consistent = True
                break
        if consistent:
            out[i] = (j, v_sim, "multimodal_audio_visual")
    return out


def align_candidate_to_source(
    ref_vis: np.ndarray,
    cut_vis: np.ndarray,
    ref_audio: np.ndarray | None,
    cut_audio: np.ndarray | None,
    ref_spec_ctx: np.ndarray,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run 4-stage multimodal alignment returning sorted trace entries and diagnostics."""
    n_cut = len(cut_vis)
    stage1 = _stage1_visual_unique(ref_vis, cut_vis)
    stage2 = _linear_bridge(ref_vis, cut_vis, stage1, max_gap=32, min_sim=0.90, label="visual_bridge")

    # Only compute candidate spectrogram & Stage 3 if there are significant unmatched frames
    unmatched_ratio = 1.0 - (len(stage2) / max(1, n_cut))
    if unmatched_ratio > 0.03 and ref_audio is not None and cut_audio is not None:
        cut_spec = compute_audio_spectrogram(cut_audio, n_cut)
        cut_spec_ctx = stack_spec_context(cut_spec)
        stage3 = _stage3_audio_visual_disambiguate(
            ref_vis, cut_vis, ref_audio, cut_audio, ref_spec_ctx, cut_spec_ctx, stage2
        )
        stage4 = _linear_bridge(ref_vis, cut_vis, stage3, max_gap=16, min_sim=0.82, label="multimodal_bridge")
    else:
        stage3 = stage2
        stage4 = stage2

    trace = [
        {
            "candidate_s": i / FPS,
            "source_s": j / FPS,
            "similarity": round(float(q), 4),
            "method": m,
        }
        for i, (j, q, m) in sorted(stage4.items())
    ]
    diag = {
        "candidate_frames": n_cut,
        "stage1_visual_unique": len(stage1),
        "stage2_visual_bridged": len(stage2),
        "stage3_multimodal": len(stage3),
        "stage4_final": len(stage4),
        "visual_only_fraction": round(len(stage1) / max(1, n_cut), 4),
        "trace_fraction": round(len(stage4) / max(1, n_cut), 4),
    }
    return trace, diag


def estimate_original_audio_fraction(
    ref_audio: np.ndarray | None,
    cut_audio: np.ndarray | None,
    tracks: list[dict[str, Any]],
) -> tuple[float, dict[str, Any]]:
    """Decoy-checked fraction of aligned moments preserving original source audio."""
    if ref_audio is None or len(ref_audio) < AUDIO_RATE:
        return 1.0, {"usable_witnesses": 0, "matched_witnesses": 0, "note": "source_has_no_audio"}
    if cut_audio is None or len(cut_audio) < AUDIO_RATE // 2:
        return 0.0, {"usable_witnesses": 0, "matched_witnesses": 0, "note": "candidate_has_no_audio"}
    if not tracks:
        return 0.0, {"usable_witnesses": 0, "matched_witnesses": 0, "note": "no_aligned_frames"}

    # Sample up to ~150 evenly spaced aligned witnesses (~1 per second, capped for very long clips)
    stride = max(FPS, len(tracks) // 150)
    sampled = tracks[::stride]
    if len(sampled) < 8:
        sampled = tracks[:: max(1, len(tracks) // 12)]

    usable = 0
    yes = 0
    aligned_peaks: list[float] = []
    decoy_peaks: list[float] = []

    half_win = AUDIO_RATE // 4
    win_len = AUDIO_RATE // 2
    cand_half = int(0.7 * AUDIO_RATE)
    cand_len = int(1.4 * AUDIO_RATE)

    for w in sampled:
        p = float(w["candidate_s"])
        t = float(w["source_s"])
        a = int(round(t * AUDIO_RATE)) - half_win
        b = int(round(p * AUDIO_RATE)) - cand_half
        if a < 0 or b < 0 or a + win_len > len(ref_audio) or b + cand_len > len(cut_audio):
            continue
        y = cut_audio[b : b + cand_len]
        aligned = _peak_ncc(ref_audio[a : a + win_len], y)
        if aligned is None:
            continue
        usable += 1
        decoy = 0.0
        for offset_s in (25, -25, 60, -60, 120):
            at = a + offset_s * AUDIO_RATE
            if at < 0 or at + win_len > len(ref_audio):
                continue
            other = _peak_ncc(ref_audio[at : at + win_len], y)
            if other is not None and other > decoy:
                decoy = other
        aligned_peaks.append(aligned)
        decoy_peaks.append(decoy)
        if aligned >= 0.50 and aligned >= 3.0 * decoy:
            yes += 1

    if usable == 0:
        # Source audio was silent during all matched frames (very rare)
        return 0.0 if len(tracks) < 4 else 1.0, {
            "usable_witnesses": 0,
            "matched_witnesses": 0,
            "note": "insufficient_active_source_audio",
        }
    frac = yes / usable
    return frac, {
        "usable_witnesses": usable,
        "matched_witnesses": yes,
        "median_aligned_ncc": round(float(median(aligned_peaks)), 4),
        "median_decoy_ncc": round(float(median(decoy_peaks)), 4),
    }


def _linear_blocks(
    tracks: list[dict[str, Any]],
    lo_src: float,
    hi_src: float,
    *,
    margin: float = 2.0,
    candidate_gap: float = 6.0,
    linear_tolerance: float = 0.75,
) -> list[list[dict[str, Any]]]:
    """Candidate-contiguous linear playback stretches overlapping [lo_src-margin, hi_src+margin]."""
    rows = [w for w in tracks if lo_src - margin <= w["source_s"] <= hi_src + margin]
    rows.sort(key=lambda w: w["candidate_s"])
    out: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    for w in rows:
        if current:
            last = current[-1]
            ds = w["source_s"] - last["source_s"]
            dc = w["candidate_s"] - last["candidate_s"]
            if dc > candidate_gap or abs(ds - dc) > linear_tolerance or ds < -0.5:
                out.append(current)
                current = []
        current.append(w)
    if current:
        out.append(current)
    return out


def score_single_event(event: dict[str, Any], tracks: list[dict[str, Any]]) -> dict[str, Any]:
    """Measure 3-phase coverage (setup, action, outcome) on best single continuous block."""
    a = float(event["start_s"])
    b = float(event["action_s"])
    c = float(event["end_s"])
    mid = (b + c) / 2.0

    # Ensure every phase has >= 0.25s width (avoids zero-width bug when start_s == action_s)
    w_setup = (a, min(c, max(b, a + 0.25)))
    w_action = (b, min(c, max(mid, b + 0.25)))
    w_outcome = (max(a, min(mid, c - 0.25)), c)
    windows = (w_setup, w_action, w_outcome)

    half_step = 0.5 / FPS  # 0.125s half-frame duration at 4 fps
    blocks = _linear_blocks(tracks, a, c)

    best: tuple[float, float, list[float], list[dict[str, Any]], tuple[float, float]] | None = None
    duplicate_blocks = 0
    for block in blocks:
        if len(block) < 2 and (c - a) >= 0.5:
            continue
        lo = min(w["source_s"] for w in block) - half_step
        hi = max(w["source_s"] for w in block) + half_step
        # Must overlap the event core [a, c]
        event_overlap = max(0.0, min(hi, c) - max(lo, a))
        if event_overlap <= 0.0:
            continue
        duplicate_blocks += 1
        vals = [clamp01(max(0.0, min(hi, y) - max(lo, x)) / max(1e-6, y - x)) for x, y in windows]
        cov = min(vals)
        focus_overlap = max(0.0, min(hi, c + 0.8) - max(lo, a - 0.6))
        cand_key = (cov, focus_overlap)
        if best is None or cand_key > (best[0], best[1]):
            best = (cov, focus_overlap, vals, block, (lo, hi))

    if best is None:
        return {
            "id": event["id"],
            "source_window": [round(a, 2), round(b, 2), round(c, 2)],
            "coverage": 0.0,
            "credit": 0.0,
            "missing": True,
            "phase_coverage": [0.0, 0.0, 0.0],
            "source_span": None,
            "candidate_span": None,
            "matched_blocks": 0,
        }

    cov, _, vals, block, (lo, hi) = best
    c_times = [w["candidate_s"] for w in block]
    return {
        "id": event["id"],
        "source_window": [round(a, 2), round(b, 2), round(c, 2)],
        "coverage": round(cov, 4),
        "credit": round(cov * cov, 4),
        "missing": False,
        "phase_coverage": [round(v, 4) for v in vals],
        "source_span": [round(lo, 3), round(hi, 3)],
        "candidate_span": [round(min(c_times), 3), round(max(c_times), 3)],
        "matched_blocks": duplicate_blocks,
    }


def merge_intervals(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    if not intervals:
        return []
    ordered = sorted(intervals)
    merged = [ordered[0]]
    for a, b in ordered[1:]:
        pa, pb = merged[-1]
        if a <= pb:
            merged[-1] = (pa, max(pb, b))
        else:
            merged.append((a, b))
    return merged


def compute_focus_fraction(
    event_results: list[dict[str, Any]],
    events: list[dict[str, Any]],
    duration_s: float,
) -> tuple[float, float]:
    """Compute union of useful source seconds within [start_s-0.6, end_s+0.8] over duration."""
    if duration_s <= 0.0:
        return 0.0, 0.0
    intervals: list[tuple[float, float]] = []
    for res, ev in zip(event_results, events):
        span = res.get("source_span")
        if not span:
            continue
        lo = max(float(ev["start_s"]) - 0.6, float(span[0]))
        hi = min(float(ev["end_s"]) + 0.8, float(span[1]))
        if hi > lo:
            intervals.append((lo, hi))
    merged = merge_intervals(intervals)
    useful_s = sum(b - a for a, b in merged)
    return clamp01(useful_s / duration_s), useful_s


def compute_chronological_stats(event_results: list[dict[str, Any]]) -> dict[str, Any]:
    """Check whether matched events appear in chronological source order."""
    placed = [
        (idx, 0.5 * (r["candidate_span"][0] + r["candidate_span"][1]))
        for idx, r in enumerate(event_results)
        if not r["missing"] and r.get("candidate_span")
    ]
    n = len(placed)
    if n < 2:
        return {"matched_events": n, "inversions": 0, "total_pairs": 0, "order_concordance": 1.0}
    inv = 0
    total = 0
    for i in range(n):
        for j in range(i + 1, n):
            total += 1
            if placed[i][1] > placed[j][1] + 0.5:
                inv += 1
    return {
        "matched_events": n,
        "inversions": inv,
        "total_pairs": total,
        "order_concordance": round(1.0 - inv / total, 4),
    }


def evaluate_candidate(slot: dict[str, Any], force: bool = False) -> dict[str, Any]:
    """Evaluate a single P01 candidate slot and return full receipt dictionary."""
    t0 = time.monotonic()
    task_id = slot["task_id"]
    system = slot["system"]

    if not force:
        existing = load_receipt("P01", task_id, system)
        if (
            existing
            and existing.get("rule_version") == RULE_VERSION
            and existing.get("candidate_sha256") == slot.get("candidate_sha256")
            and existing.get("status") in ("scored", "terminal_zero")
        ):
            return existing

    if slot["status"] == "terminal_zero":
        return {
            "family": "P01",
            "task_id": task_id,
            "system": system,
            "status": "terminal_zero",
            "score": 0.0,
            "rule_version": RULE_VERSION,
            "candidate_sha256": slot.get("candidate_sha256"),
            "manifest_sha256": slot.get("manifest_sha256", ""),
            "reason": "terminal_zero_refusal",
        }

    if slot["status"] != "ready" or not slot.get("video_path"):
        return {
            "family": "P01",
            "task_id": task_id,
            "system": system,
            "status": "pending",
            "score": None,
            "rule_version": RULE_VERSION,
            "candidate_sha256": slot.get("candidate_sha256"),
            "manifest_sha256": slot.get("manifest_sha256", ""),
        }

    video_path = Path(slot["video_path"])
    try:
        actual_sha = sha256_file(video_path)
        expected_sha = slot.get("candidate_sha256")
        if expected_sha and actual_sha != expected_sha:
            raise RuntimeError(f"Candidate SHA mismatch: expected {expected_sha}, got {actual_sha}")

        contract = load_contract(task_id)
        events_data, ref_vis, ref_audio, ref_spec_ctx = load_or_build_source_cache(task_id)
        events = events_data["events"]
        if contract.get("event_ids") and contract["event_ids"] != [e["id"] for e in events]:
            raise RuntimeError(f"Contract event_ids mismatch with events.json for {task_id}")

        probe = ffprobe_info(video_path)
        duration_s = float(probe["duration_s"])
        if duration_s <= 0.0:
            raise RuntimeError(f"Invalid zero duration video: {video_path}")

        cut_vis = extract_visual_features(video_path)
        cut_audio = extract_audio_4k(video_path)

        trace, align_diag = align_candidate_to_source(ref_vis, cut_vis, ref_audio, cut_audio, ref_spec_ctx)
        event_results = [score_single_event(ev, trace) for ev in events]
        focus_frac, useful_s = compute_focus_fraction(event_results, events, duration_s)
        audio_frac, audio_diag = estimate_original_audio_fraction(ref_audio, cut_audio, trace)
        order_stats = compute_chronological_stats(event_results)

        credits = [0.0 if r["missing"] else clamp01(r["coverage"]) ** 2 for r in event_results]
        mean_credit = mean(credits) if credits else 0.0
        phase_completeness = mean(r["coverage"] for r in event_results) if event_results else 0.0
        passed_events = sum(1 for r in event_results if not r["missing"] and r["coverage"] >= 0.8)
        matched_events = sum(1 for r in event_results if not r["missing"])
        dup_event_count = sum(1 for r in event_results if r["matched_blocks"] > 1)

        # P01 composite score formula
        raw_score = 100.0 * mean_credit * (focus_frac ** 1.5) * audio_frac
        score = round2(raw_score)

        elapsed = round(time.monotonic() - t0, 2)
        return {
            "family": "P01",
            "task_id": task_id,
            "system": system,
            "status": "scored",
            "score": score,
            "rule_version": RULE_VERSION,
            "candidate_sha256": actual_sha,
            "manifest_sha256": slot.get("manifest_sha256", ""),
            "source_sha256": events_data["input_sha256"],
            "reference_sha256": contract.get("reference_sha256"),
            "video_path": str(video_path),
            "duration_s": round(duration_s, 3),
            "runtime_s": elapsed,
            "metrics": {
                "event_count": len(events),
                "matched_events": matched_events,
                "passed_events_ge_08": passed_events,
                "duplicate_event_hits": dup_event_count,
                "mean_credit": round(mean_credit, 5),
                "phase_completeness": round(phase_completeness, 5),
                "useful_seconds": round(useful_s, 3),
                "focus_fraction": round(focus_frac, 5),
                "original_audio_fraction": round(audio_frac, 5),
                "raw_score": round(raw_score, 4),
            },
            "alignment": align_diag,
            "audio_diagnostics": audio_diag,
            "chronology": order_stats,
            "events": event_results,
        }
    except Exception as exc:
        elapsed = round(time.monotonic() - t0, 2)
        return {
            "family": "P01",
            "task_id": task_id,
            "system": system,
            "status": "error",
            "score": None,
            "rule_version": RULE_VERSION,
            "candidate_sha256": slot.get("candidate_sha256"),
            "manifest_sha256": slot.get("manifest_sha256", ""),
            "video_path": str(video_path),
            "runtime_s": elapsed,
            "error": f"{type(exc).__name__}: {exc}",
        }


def _worker_eval(args: tuple[dict[str, Any], bool, bool]) -> dict[str, Any]:
    slot, force, save = args
    res = evaluate_candidate(slot, force=force)
    if save and res.get("status") in ("scored", "terminal_zero", "error"):
        save_receipt("P01", slot["task_id"], slot["system"], res)
    return res


def prewarm_source_caches(task_ids: list[str], workers: int) -> None:
    """Build source caches in parallel (1 per unique task) before scoring candidates."""
    missing = []
    for tid in task_ids:
        ev = json.loads((REF_V1_DIR / tid / "events.json").read_text(encoding="utf-8"))
        cfile = SOURCE_CACHE_DIR / f"{tid}_{ev['input_sha256'][:12]}.npz"
        if not cfile.is_file():
            missing.append(tid)
    if not missing:
        return
    print(f"[P01] Prewarming {len(missing)} source feature caches (workers={min(workers, len(missing))})...", flush=True)
    t0 = time.monotonic()
    with ProcessPoolExecutor(max_workers=min(workers, len(missing))) as pool:
        futs = {pool.submit(load_or_build_source_cache, tid): tid for tid in missing}
        for fut in as_completed(futs):
            tid = futs[fut]
            fut.result()
            print(f"  cached {tid}", flush=True)
    print(f"[P01] Source cache prewarm done in {time.monotonic() - t0:.1f}s", flush=True)


def run_full(task_ids: list[str], systems: list[str] | None, workers: int, force: bool) -> None:
    """Evaluate all specified P01 slots and persist receipts via core.scoring_base.save_receipt."""
    prewarm_source_caches(task_ids, workers)
    slots = [
        c
        for c in collect_family_candidates("P01", task_ids=task_ids, systems=systems)
        if c["status"] in ("ready", "terminal_zero")
    ]
    print(f"[P01 RUN] Scoring {len(slots)} slots across {len(task_ids)} tasks (workers={workers}, force={force})...", flush=True)
    t0 = time.monotonic()
    done = 0
    errors = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_worker_eval, (s, force, True)) for s in slots]
        for fut in as_completed(futs):
            r = fut.result()
            done += 1
            if r["status"] == "error":
                errors += 1
                print(f"  [ERROR] {r['task_id']} {r['system']}: {r.get('error')}", flush=True)
            elif done % 20 == 0 or done == len(slots):
                print(f"  progress {done}/{len(slots)} ({time.monotonic() - t0:.1f}s elapsed, errors={errors})", flush=True)

    summary = summarize_family("P01", write_report=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="FrontierCutBench P01 Event Extraction Evaluator")
    parser.add_argument("--mode", choices=("run", "summary"), default="run")
    parser.add_argument("--tasks", nargs="+", default=None, help="Task IDs (e.g. P01-0001 P01-0002)")
    parser.add_argument("--systems", nargs="+", default=None, help="System IDs filter")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--force", action="store_true", help="Recompute even if matching receipt exists")
    args = parser.parse_args()

    if args.mode == "summary":
        summary = summarize_family("P01", write_report=True)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    tasks = args.tasks or get_family_tasks("P01")
    run_full(tasks, args.systems, args.workers, args.force)


if __name__ == "__main__":
    main()
