"""P02 (L1 Human Matting) vectorized CV evaluator for FrontierCutBench.

Formula:
  score = 100 * (geom ** 2) * min(temporal, subject, background, spot)
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import gc
import json
import math
from pathlib import Path
from statistics import mean
import subprocess
import sys
import time
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import cv2
import numpy as np

from frontiercutbench.core.media_utils import FFMPEG_BIN, ffprobe_info
from frontiercutbench.core.paths import (
    collect_family_candidates,
    get_family_tasks,
    load_contract,
    load_ref_contract,
    resolve_path,
    resolve_proof_path,
)
from frontiercutbench.core.scoring_base import (
    clamp01,
    load_receipt,
    round2,
    save_receipt,
    summarize_family,
)

RULE_VERSION = "p02-mvp-exact-v1"
EVAL_FPS = 8
GREEN_U8 = np.array([0, 255, 0], dtype=np.uint8)
GREEN_I16 = np.array([0, 255, 0], dtype=np.int16)
GREEN_F32 = np.array([0.0, 255.0, 0.0], dtype=np.float32)
K3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))  # 3px inward rim


def decode_video_raw(
    path: str | Path,
    fps: int,
    width: int,
    height: int,
    seconds: int,
    *,
    pix_fmt: str = "bgr24",
    scale_flags: str = "lanczos",
    need_scale: bool = True,
) -> np.ndarray:
    """Decode video via ffmpeg pipe at exact fps and resolution."""
    vf = f"fps={fps},scale={width}:{height}:flags={scale_flags}" if need_scale else f"fps={fps}"
    cmd = [
        FFMPEG_BIN,
        "-nostdin",
        "-v",
        "error",
        "-threads",
        "2",
        "-filter_threads",
        "1",
        "-i",
        str(path),
        "-an",
        "-t",
        str(seconds),
        "-vf",
        vf,
        "-pix_fmt",
        pix_fmt,
        "-f",
        "rawvideo",
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="ignore").strip()
        raise RuntimeError(f"ffmpeg decode failed for {path}: {err[:300]}")
    raw = proc.stdout
    frame_bytes = width * height * (3 if pix_fmt == "bgr24" else 1)
    n_frames = len(raw) // frame_bytes
    if n_frames == 0:
        raise RuntimeError(f"ffmpeg decoded 0 frames from {path}")
    arr = np.frombuffer(raw[: n_frames * frame_bytes], dtype=np.uint8)
    if pix_fmt == "bgr24":
        return arr.reshape(n_frames, height, width, 3)
    return arr.reshape(n_frames, height, width)


def _select_spot_pairs(
    src_frames: np.ndarray,
    gt_masks: np.ndarray,
    second_count: int,
    fps: int,
) -> list[dict[str, Any]]:
    """Deterministically select 12 equidistant (person, background_gap) 3x3 patch pairs
    purely from validated GT mask + source video (zero candidate leakage).
    """
    n_frames, h, w = gt_masks.shape
    k3_ones = np.ones((3, 3), dtype=np.uint8)
    pairs: list[dict[str, Any]] = []

    for m in range(12):
        t_target = (m + 0.5) * second_count / 12.0
        f_idx = min(n_frames - 1, max(0, int(round(t_target * fps))))

        # If subject temporarily absent at exact frame, search nearest within +/- 2s
        if int(gt_masks[f_idx].sum()) < 100:
            best_idx = f_idx
            best_area = int(gt_masks[f_idx].sum())
            for delta in range(1, 2 * fps + 1):
                for cand_i in (f_idx - delta, f_idx + delta):
                    if 0 <= cand_i < n_frames:
                        a = int(gt_masks[cand_i].sum())
                        if a > best_area:
                            best_area = a
                            best_idx = cand_i
                if best_area >= 100:
                    break
            f_idx = best_idx

        src = src_frames[f_idx]
        gt = gt_masks[f_idx]
        gt_u8 = gt.astype(np.uint8)
        bg_u8 = (~gt).astype(np.uint8)

        # Keep 1px border away from image edge for 3x3 patch
        border_ok = np.zeros((h, w), dtype=bool)
        border_ok[2 : h - 2, 2 : w - 2] = True

        # Source colour distinct from pure green #00FF00 (threshold >= 80)
        dist_green = np.linalg.norm(src.astype(np.float32) - GREEN_F32, axis=2)

        def valid_mask(thresh: float) -> np.ndarray:
            v = cv2.erode((dist_green >= thresh).astype(np.uint8), k3_ones) > 0
            return v & border_ok

        dist_out = cv2.distanceTransform(bg_u8, cv2.DIST_L2, 5)
        dist_in = cv2.distanceTransform(gt_u8, cv2.DIST_L2, 5)

        # Convex hull of GT foreground to find real limb/torso gaps & concavities
        ys, xs = np.nonzero(gt)
        hull_mask = np.zeros((h, w), dtype=np.uint8)
        cx, cy = w / 2.0, h / 2.0
        if len(xs) >= 10:
            pts = np.stack([xs, ys], axis=1).astype(np.int32)
            hull = cv2.convexHull(pts)
            cv2.fillConvexPoly(hull_mask, hull, 1)
            cx, cy = float(xs.mean()), float(ys.mean())

        # --- Background gap patch selection ---
        bg_xy: tuple[int, int] | None = None
        bg_kind = "fallback"
        for thresh in (80.0, 60.0, 40.0, 10.0):
            vm = valid_mask(thresh)
            # Priority 1: True concavity / gap inside convex hull (5..40px from person)
            cand_gap = (~gt) & (hull_mask > 0) & (dist_out >= 5.0) & (dist_out <= 40.0) & vm
            if np.any(cand_gap):
                # Prefer deepest clean gap interior (away from fractional edges)
                score_map = np.where(cand_gap, dist_out, -1.0)
                by, bx = np.unravel_index(int(np.argmax(score_map)), (h, w))
                bg_xy = (int(bx), int(by))
                bg_kind = "hull_gap"
                break
            # Priority 2: Near-body background (7..30px from silhouette), rotating sector by m
            cand_near = (~gt) & (dist_out >= 7.0) & (dist_out <= 30.0) & vm
            if np.any(cand_near):
                ny, nx = np.nonzero(cand_near)
                angle = (2.0 * math.pi * m) / 12.0
                dir_x, dir_y = math.cos(angle), math.sin(angle)
                proj = (nx - cx) * dir_x + (ny - cy) * dir_y
                best = int(np.argmax(proj))
                bg_xy = (int(nx[best]), int(ny[best]))
                bg_kind = "near_body"
                break
            # Priority 3: Any valid background >= 5px from person
            cand_any = (~gt) & (dist_out >= 5.0) & vm
            if np.any(cand_any):
                ny, nx = np.nonzero(cand_any)
                best = int(np.argmin((nx - cx) ** 2 + (ny - cy) ** 2))
                bg_xy = (int(nx[best]), int(ny[best]))
                bg_kind = "any_bg"
                break
        if bg_xy is None:
            bg_xy = (max(2, min(w - 3, 10)), max(2, min(h - 3, 10)))

        # --- Foreground person patch selection ---
        fg_xy: tuple[int, int] | None = None
        if len(xs) > 0:
            max_din = float(dist_in.max())
            min_in = min(4.0, max(1.5, 0.5 * max_din))
            bx, by = bg_xy
            for thresh in (80.0, 60.0, 40.0, 10.0):
                vm = valid_mask(thresh)
                cand_fg = gt & (dist_in >= min_in) & vm
                if not np.any(cand_fg):
                    cand_fg = gt & (dist_in >= 1.0) & vm
                if np.any(cand_fg):
                    fy, fx = np.nonzero(cand_fg)
                    d2_bg = (fx - bx) ** 2 + (fy - by) ** 2
                    # Prefer person patch near the gap (10..80px away)
                    near_gap = (d2_bg >= 100) & (d2_bg <= 6400)
                    if np.any(near_gap):
                        # Among near-gap interior person pixels, pick clean interior with good distance to edge
                        ng_idx = np.flatnonzero(near_gap)
                        d_vals = dist_in[fy[ng_idx], fx[ng_idx]]
                        # Balance proximity to gap and interior safety (prefer ~5..15px inside)
                        closeness = np.sqrt(d2_bg[ng_idx])
                        rank = closeness - 1.5 * np.minimum(d_vals, 12.0)
                        pick = ng_idx[int(np.argmin(rank))]
                    else:
                        # Cycle upper / mid / lower body across moments
                        y_min, y_max = float(fy.min()), float(fy.max())
                        y_target = y_min + ((m % 3) + 0.5) / 3.0 * max(1.0, y_max - y_min)
                        rank = np.abs(fy - y_target) - 2.0 * np.minimum(dist_in[fy, fx], 12.0)
                        pick = int(np.argmin(rank))
                    fg_xy = (int(fx[pick]), int(fy[pick]))
                    break
        if fg_xy is None:
            fg_xy = (int(round(cx)), int(round(cy))) if len(xs) > 0 else None

        fg_orig = None
        if fg_xy is not None:
            fx, fy = fg_xy
            fg_orig = src[fy - 1 : fy + 2, fx - 1 : fx + 2].astype(np.float32)
        bx, by = bg_xy
        bg_orig = src[by - 1 : by + 2, bx - 1 : bx + 2].astype(np.float32)

        pairs.append(
            {
                "index": m,
                "frame_idx": int(f_idx),
                "time_s": round(f_idx / float(fps), 3),
                "fg_xy": list(fg_xy) if fg_xy is not None else None,
                "bg_xy": [int(bx), int(by)],
                "bg_kind": bg_kind,
                "fg_orig": fg_orig,
                "bg_orig": bg_orig,
                "gt_fg_empty": fg_xy is None,
            }
        )
    return pairs


def load_task_reference(task_id: str, packet_dir: Path) -> dict[str, Any]:
    """Decode and precompute all source + GT mask reference structures ONCE per task."""
    cv2.setNumThreads(1)
    t0 = time.perf_counter()
    contract = load_contract(task_id)
    ref_contract = load_ref_contract(task_id)
    ma_path = resolve_proof_path(ref_contract, "validated_foreground_mask")
    ma = json.loads(ma_path.read_text(encoding="utf-8"))
    mask_path = resolve_path(ma["mask"])
    source_path = packet_dir / "Input" / "person.mp4"

    src_info = ffprobe_info(source_path)
    mask_info = ffprobe_info(mask_path)
    w, h = int(mask_info["width"]), int(mask_info["height"])
    second_count = int(contract["second_count"])

    src_need_scale = (int(src_info["width"]) != w) or (int(src_info["height"]) != h)
    src_frames = decode_video_raw(
        source_path,
        EVAL_FPS,
        w,
        h,
        second_count,
        pix_fmt="bgr24",
        scale_flags="lanczos",
        need_scale=src_need_scale,
    )
    gt_gray = decode_video_raw(
        mask_path,
        EVAL_FPS,
        w,
        h,
        second_count,
        pix_fmt="gray",
        scale_flags="neighbor",
        need_scale=False,
    )

    n_target = min(len(src_frames), len(gt_gray), second_count * EVAL_FPS)
    # Keep exact integer multiple of EVAL_FPS seconds if possible
    eff_seconds = min(second_count, n_target // EVAL_FPS)
    n_frames = eff_seconds * EVAL_FPS
    src_frames = src_frames[:n_frames]
    gt_masks = gt_gray[:n_frames] > 127
    del gt_gray

    # Resolution-scaled ribbon kernel (25x25 at 720p -> radius 12px)
    r_band = max(5, round(12 * h / 720.0))
    k_band = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_band + 1, 2 * r_band + 1))
    k_band_small = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * max(2, r_band // 2) + 1, 2 * max(2, r_band // 2) + 1)
    )
    crop_pad = max(20, round(40 * h / 720.0))

    per_frame: list[dict[str, Any]] = []
    prev_ring: np.ndarray | None = None
    prev_codec_ring_signed: np.ndarray | None = None

    for i in range(n_frames):
        src = src_frames[i]
        gt_u8 = gt_masks[i].astype(np.uint8)
        gt_area = int(gt_u8.sum())

        if gt_area > 0:
            x, y, bw, bh = cv2.boundingRect(gt_u8)
            y0 = max(0, y - crop_pad)
            y1 = min(h, y + bh + crop_pad)
            x0 = max(0, x - crop_pad)
            x1 = min(w, x + bw + crop_pad)
            gt_crop = gt_u8[y0:y1, x0:x1]
            gt_rim_crop = gt_crop - cv2.erode(gt_crop, K3)
        else:
            y0 = y1 = x0 = x1 = 0
            gt_crop = None
            gt_rim_crop = None

        ideal = np.where(gt_u8[:, :, None] > 0, src, GREEN_U8)
        # In-memory YUV420p chroma-subsampling simulation (matches H.264 YUV420p boundary tolerance)
        yuv = cv2.cvtColor(ideal, cv2.COLOR_BGR2YUV_I420)
        codec_sim = cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR_I420)
        ref_disp = cv2.blur(ideal, (3, 3)).astype(np.int16)
        codec_disp = cv2.blur(codec_sim, (3, 3)).astype(np.int16)
        codec_signed = codec_disp - ref_disp
        codec_abs_sub = np.abs(codec_signed[::5, ::5])

        outer = cv2.dilate(gt_u8, k_band)
        inner = cv2.erode(gt_u8, k_band)
        core_sub = inner[::5, ::5] > 0
        if gt_area > 0 and not np.any(core_sub):
            inner_s = cv2.erode(gt_u8, k_band_small)
            core_sub = inner_s[::5, ::5] > 0
            if not np.any(core_sub):
                core_sub = gt_u8[::5, ::5] > 0
        bg_sub = outer[::5, ::5] == 0

        band = outer != inner
        ring = np.flatnonzero(band).astype(np.int32)
        ref_ring = ref_disp.reshape(-1, 3)[ring]
        codec_ring_signed = codec_signed.reshape(-1, 3)[ring]

        if i > 0 and prev_ring is not None and ring.size > 0 and prev_ring.size > 0:
            joint = np.intersect1d(ring, prev_ring, assume_unique=True)
            if joint.size > 0:
                idx_cur = np.searchsorted(ring, joint).astype(np.int32)
                idx_prev = np.searchsorted(prev_ring, joint).astype(np.int32)
                codec_delta = np.abs(
                    codec_ring_signed[idx_cur] - prev_codec_ring_signed[idx_prev]
                )
            else:
                idx_cur = idx_prev = codec_delta = None
        else:
            idx_cur = idx_prev = codec_delta = None

        prev_ring = ring
        prev_codec_ring_signed = codec_ring_signed

        per_frame.append(
            {
                "gt_area": gt_area,
                "bbox": (y0, y1, x0, x1),
                "gt_crop": gt_crop,
                "gt_rim_crop": gt_rim_crop,
                "ring": ring,
                "ref_ring": ref_ring,
                "idx_cur": idx_cur,
                "idx_prev": idx_prev,
                "codec_delta": codec_delta,
                "ref_disp_sub": ref_disp[::5, ::5],
                "codec_abs_sub": codec_abs_sub,
                "core_sub": core_sub,
                "bg_sub": bg_sub,
                "src_sub": src[::5, ::5].astype(np.int16),
            }
        )

    spot_pairs = _select_spot_pairs(src_frames, gt_masks, eff_seconds, EVAL_FPS)
    gt_fg_fracs = [float(gt_masks[i].mean()) for i in range(n_frames)]

    return {
        "task_id": task_id,
        "contract": contract,
        "source_path": str(source_path),
        "mask_path": str(mask_path),
        "source_sha256": ma.get("input_sha256"),
        "mask_sha256": ma.get("mask_sha256"),
        "width": w,
        "height": h,
        "src_duration_s": float(src_info["duration_s"]),
        "second_count": eff_seconds,
        "n_frames": n_frames,
        "src_frames": src_frames,
        "gt_masks": gt_masks,
        "per_frame": per_frame,
        "spot_pairs": spot_pairs,
        "mean_gt_fg_frac": float(mean(gt_fg_fracs)),
        "prep_time_s": round(time.perf_counter() - t0, 2),
    }


def _evaluate_frames_against_ref(
    cand_frames: np.ndarray,
    ref: dict[str, Any],
) -> dict[str, Any]:
    """Core vectorized measurement of candidate frames against precomputed task reference."""
    n_frames = ref["n_frames"]
    eff_seconds = ref["second_count"]
    w, h = ref["width"], ref["height"]
    src_frames = ref["src_frames"]
    per_frame = ref["per_frame"]

    # Pad up to a couple of end frames if candidate is fractionally shorter (within duration gate)
    if len(cand_frames) < n_frames:
        pad = np.repeat(cand_frames[-1:], n_frames - len(cand_frames), axis=0)
        cand_frames = np.concatenate([cand_frames, pad], axis=0)
    elif len(cand_frames) > n_frames:
        cand_frames = cand_frames[:n_frames]

    geom_min_arr = np.empty(n_frames, dtype=np.float64)
    geom_mean_arr = np.empty(n_frames, dtype=np.float64)
    body_iou_arr = np.empty(n_frames, dtype=np.float64)
    rim_iou_arr = np.empty(n_frames, dtype=np.float64)
    far_bg_pen_arr = np.empty(n_frames, dtype=np.float64)
    temporal_arr = np.empty(n_frames, dtype=np.float64)
    subject_arr = np.empty(n_frames, dtype=np.float64)
    background_arr = np.empty(n_frames, dtype=np.float64)

    bg_src_diffs = []
    bg_green_dists = []
    lumas = []
    non_green_fracs = []
    prev_res_ring: np.ndarray | None = None

    for i in range(n_frames):
        img = cand_frames[i]
        pf = per_frame[i]
        gt_area = pf["gt_area"]

        # 1. Estimate corner screen colour
        corners = np.concatenate(
            [
                img[0:8, 0:8].reshape(-1, 3),
                img[0:8, w - 8 : w].reshape(-1, 3),
                img[h - 8 : h, 0:8].reshape(-1, 3),
                img[h - 8 : h, w - 8 : w].reshape(-1, 3),
            ],
            axis=0,
        )
        screen = np.median(corners, axis=0).astype(np.float32)
        screen_i16 = np.rint(screen).astype(np.int16)

        # 2. Geometry: body IoU, 3px inward rim IoU, far-background penalty
        if gt_area == 0:
            sampled = img[::4, ::4].astype(np.int16)
            ng_frac = float((np.max(np.abs(sampled - screen_i16), axis=2) > 40).mean())
            g_val = 1.0 if ng_frac < 0.005 else max(0.0, 1.0 - ng_frac * 5.0)
            body_iou_arr[i] = g_val
            rim_iou_arr[i] = g_val
            far_bg_pen_arr[i] = 1.0
            geom_min_arr[i] = g_val
            geom_mean_arr[i] = g_val
        else:
            y0, y1, x0, x1 = pf["bbox"]
            src_c = src_frames[i, y0:y1, x0:x1]
            img_c = img[y0:y1, x0:x1]
            gt_c = pf["gt_crop"]
            gt_rim_c = pf["gt_rim_crop"]

            direction = src_c.astype(np.float32) - screen
            denom = np.maximum(1.0, np.sum(direction * direction, axis=2))
            alpha = np.sum((img_c.astype(np.float32) - screen) * direction, axis=2) / denom
            pred_c = (alpha >= 0.5).astype(np.uint8)

            inter_b = int(np.count_nonzero(pred_c & gt_c))
            union_b = int(np.count_nonzero(pred_c | gt_c))
            body_iou = inter_b / max(1, union_b)

            pred_rim = pred_c - cv2.erode(pred_c, K3)
            inter_r = int(np.count_nonzero(pred_rim & gt_rim_c))
            union_r = int(np.count_nonzero(pred_rim | gt_rim_c))
            rim_iou = inter_r / max(1, union_r)

            sampled = img[::4, ::4].astype(np.int16)
            non_green = np.max(np.abs(sampled - screen_i16), axis=2) > 40
            non_green[(y0 + 3) // 4 : (y1 + 3) // 4, (x0 + 3) // 4 : (x1 + 3) // 4] = False
            far_bg_pen = gt_area / max(1, gt_area + 16 * int(np.count_nonzero(non_green)))

            body_iou_arr[i] = body_iou
            rim_iou_arr[i] = rim_iou
            far_bg_pen_arr[i] = far_bg_pen
            geom_min_arr[i] = min(body_iou, rim_iou) * far_bg_pen
            geom_mean_arr[i] = 0.5 * (body_iou + rim_iou) * far_bg_pen

        # 3. Temporal stability, Subject color fidelity, Background green purity
        disp = cv2.blur(img, (3, 3)).astype(np.int16)
        ring = pf["ring"]
        if ring.size > 0:
            res_ring = disp.reshape(-1, 3)[ring] - pf["ref_ring"]
            idx_cur = pf["idx_cur"]
            if i > 0 and prev_res_ring is not None and idx_cur is not None and idx_cur.size > 0:
                now = res_ring[idx_cur]
                before = prev_res_ring[pf["idx_prev"]]
                temporal_arr[i] = float(
                    ((np.abs(now - before) - pf["codec_delta"]).max(axis=1) <= 40).mean()
                )
            else:
                temporal_arr[i] = 1.0
            prev_res_ring = res_ring
        else:
            temporal_arr[i] = 1.0
            prev_res_ring = None

        disp_sub = disp[::5, ::5]
        small_ok = (np.abs(disp_sub - pf["ref_disp_sub"]) - pf["codec_abs_sub"]).max(axis=2) <= 32
        core_sub = pf["core_sub"]
        bg_sub = pf["bg_sub"]
        subject_arr[i] = float(small_ok[core_sub].mean()) if np.any(core_sub) else 1.0
        background_arr[i] = float(small_ok[bg_sub].mean()) if np.any(bg_sub) else 1.0

        # 4. Hard-gate diagnostics (sampled every 4th frame for speed)
        if i % 4 == 0:
            img_sub = img[::5, ::5].astype(np.int16)
            lumas.append(float(img_sub.mean()))
            non_green_fracs.append(float((np.max(np.abs(img_sub - GREEN_I16), axis=2) > 40).mean()))
            if np.any(bg_sub):
                bg_src_diffs.append(float(np.abs(img_sub[bg_sub] - pf["src_sub"][bg_sub]).mean()))
                bg_green_dists.append(
                    float(np.max(np.abs(img_sub[bg_sub] - GREEN_I16), axis=1).mean())
                )

    # 5. 12 equidistant source-labelled (person, background gap) spot checks
    spot_details = []
    spot_scores = []
    for sp in ref["spot_pairs"]:
        fi = sp["frame_idx"]
        img_sp = cand_frames[fi]
        bx, by = sp["bg_xy"]
        bg_patch = img_sp[by - 1 : by + 2, bx - 1 : bx + 2].astype(np.float32)
        bg_dir = sp["bg_orig"] - GREEN_F32
        bg_ret = np.sum((bg_patch - GREEN_F32) * bg_dir, axis=2) / np.maximum(
            1.0, np.sum(bg_dir * bg_dir, axis=2)
        )
        bg_residual = float(np.clip(bg_ret, 0.0, 1.0).mean())

        if sp["gt_fg_empty"] or sp["fg_xy"] is None:
            person_ret = 1.0
        else:
            fx, fy = sp["fg_xy"]
            fg_patch = img_sp[fy - 1 : fy + 2, fx - 1 : fx + 2].astype(np.float32)
            fg_dir = sp["fg_orig"] - GREEN_F32
            fg_ret = np.sum((fg_patch - GREEN_F32) * fg_dir, axis=2) / np.maximum(
                1.0, np.sum(fg_dir * fg_dir, axis=2)
            )
            person_ret = float(np.clip(fg_ret, 0.0, 1.0).mean())

        pair_score = min(person_ret, 1.0 - bg_residual)
        spot_scores.append(pair_score)
        spot_details.append(
            {
                "time_s": sp["time_s"],
                "fg_xy": sp["fg_xy"],
                "bg_xy": sp["bg_xy"],
                "bg_kind": sp["bg_kind"],
                "person_retention": round(person_ret, 4),
                "bg_residual": round(bg_residual, 4),
                "pair_score": round(pair_score, 4),
            }
        )

    # 6. Per-second aggregation
    def sec_means(arr: np.ndarray) -> np.ndarray:
        return arr.reshape(eff_seconds, EVAL_FPS).mean(axis=1)

    geom_min_secs = sec_means(geom_min_arr)
    geom_mean_secs = sec_means(geom_mean_arr)
    temp_secs = sec_means(temporal_arr)
    subj_secs = sec_means(subject_arr)
    bg_secs = sec_means(background_arr)

    geom_min = clamp01(float(geom_min_secs.mean()))
    geom_mean = clamp01(float(geom_mean_secs.mean()))
    body_iou_mean = clamp01(float(body_iou_arr.mean()))
    rim_iou_mean = clamp01(float(rim_iou_arr.mean()))
    far_bg_pen_mean = clamp01(float(far_bg_pen_arr.mean()))

    temporal_p10 = clamp01(float(np.percentile(temp_secs, 10)))
    subject_p10 = clamp01(float(np.percentile(subj_secs, 10)))
    background_p10 = clamp01(float(np.percentile(bg_secs, 10)))
    spot = clamp01(float(mean(spot_scores)))

    mean_luma = float(mean(lumas)) if lumas else 0.0
    mean_non_green = float(mean(non_green_fracs)) if non_green_fracs else 0.0
    mean_bg_src_diff = float(mean(bg_src_diffs)) if bg_src_diffs else 999.0
    mean_bg_green_dist = float(mean(bg_green_dists)) if bg_green_dists else 0.0

    # 7. Hard gates
    gate_reason = None
    gate_evidence = None
    if mean_luma < 2.0:
        gate_reason = "all_black_video"
        gate_evidence = f"mean_luma={mean_luma:.2f}"
    elif mean_non_green < 0.002 and ref["mean_gt_fg_frac"] > 0.02:
        gate_reason = "all_green_blank_subject"
        gate_evidence = f"non_green_frac={mean_non_green:.5f}, gt_fg_frac={ref['mean_gt_fg_frac']:.4f}"
    elif background_p10 < 0.05 and mean_bg_src_diff < 15.0:
        gate_reason = "unmatted_original_copy"
        gate_evidence = f"background_p10={background_p10:.4f}, mean_bg_diff_vs_src={mean_bg_src_diff:.2f}"
    elif background_p10 < 0.01 and mean_bg_green_dist > 120.0:
        gate_reason = "non_green_background"
        gate_evidence = f"background_p10={background_p10:.4f}, mean_bg_green_dist={mean_bg_green_dist:.1f}"

    quality_min = min(temporal_p10, subject_p10, background_p10, spot)
    if gate_reason is not None:
        score_primary = 0.0
        score_min_sq = 0.0
        score_min_lin = 0.0
    else:
        # geom = mean(body_iou, rim_iou) * far_bg_pen, squared, times min(temporal, subject, background, spot)
        score_primary = round2(100.0 * (geom_mean ** 2) * quality_min)
        score_min_sq = round2(100.0 * (geom_min ** 2) * quality_min)
        score_min_lin = round2(100.0 * geom_min * quality_min)

    return {
        "score": score_primary,
        "score_variants": {
            "mean_sq_with_spot": score_primary,
            "min_sq_with_spot": score_min_sq,
            "min_linear_with_spot": score_min_lin,
            "mean_sq_no_spot": 0.0
            if gate_reason
            else round2(100.0 * (geom_mean ** 2) * min(temporal_p10, subject_p10, background_p10)),
        },
        "gate_failed": gate_reason,
        "gate_evidence": gate_evidence,
        "factors": {
            "composite_iou": round(geom_mean, 5),
            "composite_iou_min": round(geom_min, 5),
            "body_iou_mean": round(body_iou_mean, 5),
            "boundary_3px_iou_mean": round(rim_iou_mean, 5),
            "far_bg_penalty_mean": round(far_bg_pen_mean, 5),
            "temporal_stability": round(temporal_p10, 5),
            "fg_color_fidelity": round(subject_p10, 5),
            "bg_cleanliness": round(background_p10, 5),
            "gap_precision": round(spot, 5),
            "bottleneck_factor": min(
                [
                    ("temporal", temporal_p10),
                    ("subject", subject_p10),
                    ("background", background_p10),
                    ("spot", spot),
                ],
                key=lambda kv: kv[1],
            )[0],
        },
        "diagnostics": {
            "mean_luma": round(mean_luma, 2),
            "mean_non_green_frac": round(mean_non_green, 5),
            "mean_bg_src_diff": round(mean_bg_src_diff, 2),
            "mean_bg_green_dist": round(mean_bg_green_dist, 2),
            "second_count": eff_seconds,
            "eval_fps": EVAL_FPS,
        },
        "spot_checks": spot_details,
        "per_second_geom": [round(float(x), 4) for x in geom_mean_secs],
    }


def evaluate_candidate(cand: dict[str, Any], ref: dict[str, Any]) -> dict[str, Any]:
    """Evaluate one candidate delivery against precomputed task reference."""
    t0 = time.perf_counter()
    base_receipt: dict[str, Any] = {
        "family": "P02",
        "task_id": cand["task_id"],
        "system": cand["system"],
        "rule_version": RULE_VERSION,
        "manifest_sha256": cand.get("manifest_sha256", ""),
        "candidate_sha256": cand.get("candidate_sha256"),
        "source_sha256": ref["source_sha256"],
        "mask_sha256": ref["mask_sha256"],
        "video_path": cand.get("video_path"),
    }

    if cand["status"] == "terminal_zero":
        return {
            **base_receipt,
            "status": "terminal_zero",
            "score": 0.0,
            "gate_failed": "terminal_zero_refusal",
            "gate_evidence": str(cand.get("terminal_zero")),
            "runtime_s": round(time.perf_counter() - t0, 2),
        }

    vpath = cand.get("video_path")
    if not vpath or not Path(vpath).is_file():
        return {
            **base_receipt,
            "status": "error",
            "score": None,
            "error": f"Candidate video missing: {vpath}",
            "runtime_s": round(time.perf_counter() - t0, 2),
        }

    try:
        cinfo = ffprobe_info(vpath)
        if not cinfo["has_video"] or cinfo["duration_s"] <= 0:
            raise RuntimeError("Candidate has no valid video stream")

        cand_dur = float(cinfo["duration_s"])
        src_dur = float(ref["src_duration_s"])
        dur_tol = max(2.0, 0.05 * src_dur)
        if abs(cand_dur - src_dur) > dur_tol:
            return {
                **base_receipt,
                "status": "scored",
                "score": 0.0,
                "gate_failed": "duration_mismatch",
                "gate_evidence": f"cand_dur={cand_dur:.2f}s vs src_dur={src_dur:.2f}s (tol={dur_tol:.2f}s)",
                "cand_meta": {
                    "width": cinfo["width"],
                    "height": cinfo["height"],
                    "fps": round(cinfo["fps"], 3),
                    "duration_s": round(cand_dur, 3),
                },
                "runtime_s": round(time.perf_counter() - t0, 2),
            }

        cand_need_scale = (int(cinfo["width"]) != ref["width"]) or (int(cinfo["height"]) != ref["height"])
        cand_frames = decode_video_raw(
            vpath,
            EVAL_FPS,
            ref["width"],
            ref["height"],
            ref["second_count"],
            pix_fmt="bgr24",
            scale_flags="lanczos",
            need_scale=cand_need_scale,
        )
        if len(cand_frames) < int(0.95 * ref["n_frames"]):
            return {
                **base_receipt,
                "status": "scored",
                "score": 0.0,
                "gate_failed": "truncated_video",
                "gate_evidence": f"decoded={len(cand_frames)} < 95% of expected {ref['n_frames']}",
                "runtime_s": round(time.perf_counter() - t0, 2),
            }

        res = _evaluate_frames_against_ref(cand_frames, ref)
        return {
            **base_receipt,
            "status": "scored",
            "cand_meta": {
                "width": cinfo["width"],
                "height": cinfo["height"],
                "fps": round(cinfo["fps"], 3),
                "duration_s": round(cand_dur, 3),
            },
            **res,
            "runtime_s": round(time.perf_counter() - t0, 2),
        }
    except Exception as exc:
        return {
            **base_receipt,
            "status": "error",
            "score": None,
            "error": f"{type(exc).__name__}: {exc}",
            "runtime_s": round(time.perf_counter() - t0, 2),
        }


def run_synthetic_controls(ref: dict[str, Any]) -> dict[str, float]:
    """Verify monotonic sanity on synthetic controls built from real task reference."""
    n = min(ref["n_frames"], 64)  # first 8 seconds
    sub_ref = dict(ref)
    sub_ref["n_frames"] = n
    sub_ref["second_count"] = n // EVAL_FPS
    sub_ref["src_frames"] = ref["src_frames"][:n]
    sub_ref["gt_masks"] = ref["gt_masks"][:n]
    sub_ref["per_frame"] = ref["per_frame"][:n]
    sub_ref["spot_pairs"] = _select_spot_pairs(
        sub_ref["src_frames"], sub_ref["gt_masks"], sub_ref["second_count"], EVAL_FPS
    )

    k1 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k8 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    gt = sub_ref["gt_masks"]
    src = sub_ref["src_frames"]

    def make_comp(mask_arr: np.ndarray, bg_col: np.ndarray = GREEN_U8) -> np.ndarray:
        return np.where(mask_arr[:, :, :, None], src, bg_col)

    controls = {
        "ideal": make_comp(gt),
        "erode1": make_comp(np.array([cv2.erode(m.astype(np.uint8), k1) > 0 for m in gt])),
        "erode3": make_comp(np.array([cv2.erode(m.astype(np.uint8), K3) > 0 for m in gt])),
        "erode8": make_comp(np.array([cv2.erode(m.astype(np.uint8), k8) > 0 for m in gt])),
        "unmatted_src": src.copy(),
        "wrong_bg_darkgreen": make_comp(gt, np.array([0, 128, 0], dtype=np.uint8)),
        "all_green": np.broadcast_to(GREEN_U8, src.shape).copy(),
        "all_black": np.zeros_like(src),
    }
    out = {}
    for name, frames in controls.items():
        r = _evaluate_frames_against_ref(frames, sub_ref)
        out[name] = r["score"]
    return out


def generate_contact_sheet(
    ref: dict[str, Any],
    cand: dict[str, Any],
    receipt: dict[str, Any],
    out_path: Path,
    *,
    num_moments: int = 4,
) -> Path:
    """Create 4-column visual verification sheet:
    [Source + Spot Boxes | GT Mask Overlay | Candidate | Error Map (TP=white, FP=red, FN=blue)]
    """
    w, h = ref["width"], ref["height"]
    cand_frames = decode_video_raw(
        cand["video_path"],
        EVAL_FPS,
        w,
        h,
        ref["second_count"],
        pix_fmt="bgr24",
        scale_flags="lanczos",
    )
    # Pick evenly spaced spot moments from the 12 spot pairs
    idxs = np.linspace(0, len(ref["spot_pairs"]) - 1, num_moments, dtype=int)
    tile_w, tile_h = 400, round(400 * h / w)
    rows = []

    for sp_i in idxs:
        sp = ref["spot_pairs"][int(sp_i)]
        fi = min(sp["frame_idx"], len(cand_frames) - 1)
        src = ref["src_frames"][fi].copy()
        gt = ref["gt_masks"][fi]
        cimg = cand_frames[fi].copy()

        # Predicted foreground via same screen projection
        corners = np.concatenate(
            [
                cimg[0:8, 0:8].reshape(-1, 3),
                cimg[0:8, w - 8 : w].reshape(-1, 3),
                cimg[h - 8 : h, 0:8].reshape(-1, 3),
                cimg[h - 8 : h, w - 8 : w].reshape(-1, 3),
            ],
            axis=0,
        )
        screen = np.median(corners, axis=0).astype(np.float32)
        direction = src.astype(np.float32) - screen
        denom = np.maximum(1.0, np.sum(direction * direction, axis=2))
        alpha = np.sum((cimg.astype(np.float32) - screen) * direction, axis=2) / denom
        pred = alpha >= 0.5

        # Panel 1: Source + Spot boxes (cyan=FG, magenta=BG gap)
        p1 = src.copy()
        if sp["fg_xy"] is not None:
            fx, fy = sp["fg_xy"]
            cv2.rectangle(p1, (fx - 8, fy - 8), (fx + 8, fy + 8), (255, 255, 0), 2)
        bx, by = sp["bg_xy"]
        cv2.rectangle(p1, (bx - 8, by - 8), (bx + 8, by + 8), (255, 0, 255), 2)
        cv2.putText(
            p1,
            f"SRC t={sp['time_s']:.1f}s ({sp['bg_kind']})",
            (10, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2,
        )

        # Panel 2: GT Mask overlay (magenta = true bg)
        p2 = src.copy()
        p2[~gt] = (p2[~gt].astype(np.float32) * 0.35 + np.array([180, 0, 180]) * 0.65).astype(
            np.uint8
        )
        cv2.putText(p2, "GT MASK", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        # Panel 3: Candidate
        p3 = cimg.copy()
        sd = receipt.get("spot_checks", [{}])[int(sp_i)] if receipt.get("spot_checks") else {}
        cv2.putText(
            p3,
            f"{cand['system']} fg={sd.get('person_retention', 0):.2f} bgR={sd.get('bg_residual', 0):.2f}",
            (10, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 0, 255),
            2,
        )

        # Panel 4: Error map (TP=light gray, FP=red, FN=blue, TN=dark green)
        p4 = np.zeros_like(src)
        p4[~gt & ~pred] = (10, 50, 10)
        p4[gt & pred] = (210, 210, 210)
        p4[~gt & pred] = (0, 0, 255)   # FP = RED (unremoved background)
        p4[gt & ~pred] = (255, 100, 0) # FN = BLUE (missing person)
        biou = np.count_nonzero(gt & pred) / max(1, np.count_nonzero(gt | pred))
        cv2.putText(
            p4,
            f"ERR (R=FP B=FN) bIoU={biou:.3f}",
            (10, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
        )

        row = np.hstack(
            [cv2.resize(im, (tile_w, tile_h), interpolation=cv2.INTER_AREA) for im in (p1, p2, p3, p4)]
        )
        rows.append(row)

    # Header bar
    header = np.zeros((42, tile_w * 4, 3), dtype=np.uint8)
    f = receipt.get("factors", {})
    title = (
        f"{cand['task_id']} | {cand['system']} | SCORE={receipt.get('score')} "
        f"| geom={f.get('composite_iou', 0):.3f} (b={f.get('body_iou_mean', 0):.3f} r={f.get('boundary_3px_iou_mean', 0):.3f}) "
        f"temp={f.get('temporal_stability', 0):.3f} subj={f.get('fg_color_fidelity', 0):.3f} bg={f.get('bg_cleanliness', 0):.3f} spot={f.get('gap_precision', 0):.3f}"
    )
    if receipt.get("gate_failed"):
        title += f" | GATE={receipt['gate_failed']}"
    cv2.putText(header, title, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
    canvas = np.vstack([header, *rows])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)
    return out_path


def _process_one_task(
    task_id: str,
    task_cands: list[dict[str, Any]],
    *,
    cand_workers: int,
    save_receipts: bool,
    force: bool,
    run_controls: bool = False,
) -> dict[str, Any]:
    """Worker entrypoint: load task ref once, evaluate all selected candidates in parallel."""
    cv2.setNumThreads(1)
    to_eval = []
    cached = []
    for c in task_cands:
        if c["status"] not in ("ready", "terminal_zero"):
            continue
        if save_receipts and not force:
            existing = load_receipt("P02", task_id, c["system"])
            if (
                existing
                and existing.get("status") in ("scored", "terminal_zero")
                and existing.get("rule_version") == RULE_VERSION
                and existing.get("candidate_sha256") == c.get("candidate_sha256")
            ):
                cached.append(existing)
                continue
        to_eval.append(c)

    if not to_eval:
        return {"task_id": task_id, "receipts": cached, "controls": None, "prep_time_s": 0.0}

    packet_dir = Path(to_eval[0]["packet_dir"])
    ref = load_task_reference(task_id, packet_dir)
    controls = run_synthetic_controls(ref) if run_controls else None

    results: list[dict[str, Any]] = list(cached)
    with ThreadPoolExecutor(max_workers=max(1, cand_workers)) as pool:
        futs = {pool.submit(evaluate_candidate, c, ref): c for c in to_eval}
        for fut in as_completed(futs):
            rec = fut.result()
            if save_receipts:
                save_receipt("P02", task_id, rec["system"], rec)
            results.append(rec)

    prep_t = ref["prep_time_s"]
    del ref
    gc.collect()
    return {"task_id": task_id, "receipts": results, "controls": controls, "prep_time_s": prep_t}


def run_full(
    tasks: list[str] | None,
    systems: list[str] | None,
    workers: int,
    force: bool,
) -> None:
    t_start = time.perf_counter()
    task_list = tasks or get_family_tasks("P02")
    cands = collect_family_candidates("P02", task_ids=task_list, systems=systems)
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in cands:
        by_task[c["task_id"]].append(c)

    print(
        f"=== P02 Full Evaluation ({len(by_task)} tasks, {sum(len(v) for v in by_task.values())} slots, workers={workers}) ===",
        flush=True,
    )
    task_workers = min(len(by_task), max(1, workers // 3))
    cand_workers = min(4, max(1, workers // task_workers))

    done = 0
    with ProcessPoolExecutor(max_workers=task_workers) as pool:
        futs = {
            pool.submit(
                _process_one_task,
                tid,
                tcands,
                cand_workers=cand_workers,
                save_receipts=True,
                force=force,
            ): tid
            for tid, tcands in sorted(by_task.items())
        }
        for fut in as_completed(futs):
            res = fut.result()
            done += 1
            scored = [r["score"] for r in res["receipts"] if r.get("score") is not None]
            errs = sum(1 for r in res["receipts"] if r.get("status") == "error")
            print(
                f"  [{done:2d}/{len(by_task)}] {res['task_id']} | scored={len(scored)} err={errs} "
                f"| min={min(scored) if scored else 0:.2f} max={max(scored) if scored else 0:.2f} "
                f"| prep={res['prep_time_s']:.1f}s",
                flush=True,
            )

    summary = summarize_family("P02", write_report=True)
    print(f"\nDone in {time.perf_counter() - t_start:.1f}s. Summary:")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="FrontierCutBench P02 (L1 Human Matting) CV Evaluator")
    parser.add_argument("--mode", choices=["run", "summary"], default="run")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--tasks", nargs="*", default=None)
    parser.add_argument("--systems", nargs="*", default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if args.mode == "summary":
        summary = summarize_family("P02", write_report=True)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    run_full(
        tasks=args.tasks,
        systems=args.systems,
        workers=args.workers,
        force=args.force,
    )


if __name__ == "__main__":
    main()
