"""Fast media utilities (ffmpeg/ffprobe, clip encoding, contact sheets, audio PCM)."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any
import numpy as np

FFMPEG_BIN = os.environ.get("FFMPEG_BIN") or shutil.which("ffmpeg") or "ffmpeg"
FFPROBE_BIN = os.environ.get("FFPROBE_BIN") or shutil.which("ffprobe") or "ffprobe"


def ffprobe_info(path: str | Path) -> dict[str, Any]:
    cmd = [
        FFPROBE_BIN,
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    info = json.loads(proc.stdout)
    fmt = info.get("format", {})
    streams = info.get("streams", [])
    vstream = next((s for s in streams if s.get("codec_type") == "video"), None)
    astream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    duration = float(fmt.get("duration") or (vstream.get("duration") if vstream else 0) or 0)
    fps = 0.0
    if vstream:
        r = vstream.get("avg_frame_rate") or vstream.get("r_frame_rate") or "0/1"
        if "/" in r:
            num, den = r.split("/", 1)
            fps = float(num) / float(den) if float(den) else 0.0
        else:
            fps = float(r)
    return {
        "duration_s": duration,
        "width": int(vstream["width"]) if vstream and "width" in vstream else 0,
        "height": int(vstream["height"]) if vstream and "height" in vstream else 0,
        "fps": fps,
        "has_video": vstream is not None,
        "has_audio": astream is not None,
        "audio_sample_rate": int(astream["sample_rate"]) if astream and "sample_rate" in astream else 0,
        "raw": info,
    }


def encode_video_clip(
    path: str | Path,
    *,
    start_s: float | None = None,
    duration_s: float | None = None,
    fps: float = 2.0,
    max_height: int = 480,
    crf: int = 28,
    include_audio: bool = True,
    max_bytes: int = 16 * 1024 * 1024,
) -> bytes:
    """Encode a video (or segment) into compact standard faststart MP4 bytes suitable for Neon inlineData."""
    import tempfile

    def _run(cur_fps: float, cur_h: int, cur_crf: int) -> bytes:
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=True) as tmp:
            cmd = [FFMPEG_BIN, "-v", "error", "-y"]
            if start_s is not None and start_s > 0:
                cmd += ["-ss", f"{start_s:.3f}"]
            cmd += ["-i", str(path)]
            if duration_s is not None and duration_s > 0:
                cmd += ["-t", f"{duration_s:.3f}"]
            vf = f"fps={cur_fps},scale=-2:'min({cur_h},ih)'"
            cmd += ["-map", "0:v:0"]
            if include_audio:
                cmd += ["-map", "0:a:0?"]
            cmd += [
                "-vf", vf,
                "-c:v", "libx264",
                "-preset", "veryfast",
                "-crf", str(cur_crf),
                "-pix_fmt", "yuv420p",
                "-threads", "2",
            ]
            if include_audio:
                cmd += ["-c:a", "aac", "-ac", "1", "-ar", "24000", "-b:a", "40k"]
            else:
                cmd += ["-an"]
            cmd += ["-movflags", "+faststart", "-f", "mp4", tmp.name]
            subprocess.run(cmd, capture_output=True, check=True)
            return Path(tmp.name).read_bytes()

    data = _run(fps, max_height, crf)
    if len(data) <= max_bytes:
        return data
    # Auto-downscale if clip exceeds size limit
    for cur_fps, cur_h, cur_crf in (
        (min(fps, 1.5), min(max_height, 360), max(crf, 30)),
        (min(fps, 1.0), min(max_height, 320), max(crf, 32)),
        (0.5, 288, 34),
    ):
        data = _run(cur_fps, cur_h, cur_crf)
        if len(data) <= max_bytes:
            return data
    return data


def extract_frame_jpeg(
    path: str | Path,
    time_s: float,
    *,
    max_width: int | None = None,
    quality: int = 4,
) -> bytes:
    cmd = [FFMPEG_BIN, "-v", "error", "-ss", f"{max(0.0, time_s):.3f}", "-i", str(path), "-frames:v", "1"]
    if max_width:
        cmd += ["-vf", f"scale='min({max_width},iw)':-2"]
    cmd += ["-q:v", str(quality), "-f", "image2pipe", "-vcodec", "mjpeg", "pipe:1"]
    proc = subprocess.run(cmd, capture_output=True, check=True)
    return proc.stdout


def extract_audio_pcm(
    path: str | Path,
    *,
    sr: int = 16000,
    start_s: float | None = None,
    duration_s: float | None = None,
) -> np.ndarray:
    """Extract mono float32 PCM waveform in [-1, 1]; returns empty array if no audio."""
    cmd = [FFMPEG_BIN, "-v", "error"]
    if start_s is not None and start_s > 0:
        cmd += ["-ss", f"{start_s:.3f}"]
    cmd += ["-i", str(path)]
    if duration_s is not None and duration_s > 0:
        cmd += ["-t", f"{duration_s:.3f}"]
    cmd += ["-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "pipe:1"]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0 or not proc.stdout:
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(proc.stdout, dtype=np.float32)


def extract_contact_sheet(
    path: str | Path,
    times: list[float],
    out_path: str | Path,
    *,
    cols: int = 3,
    tile_w: int = 480,
) -> Path:
    """Create a labeled contact sheet PNG at given timestamps for visual verification."""
    import cv2

    tiles = []
    for t in times:
        raw = extract_frame_jpeg(path, t, max_width=tile_w)
        if not raw:
            continue
        arr = np.frombuffer(raw, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            continue
        cv2.rectangle(img, (0, 0), (140, 30), (0, 0, 0), -1)
        cv2.putText(
            img,
            f"t={t:.2f}s",
            (8, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
        tiles.append(img)
    if not tiles:
        raise RuntimeError(f"No frames extracted from {path}")
    h = max(im.shape[0] for im in tiles)
    w = max(im.shape[1] for im in tiles)
    rows = (len(tiles) + cols - 1) // cols
    canvas = np.zeros((rows * h, cols * w, 3), dtype=np.uint8)
    for idx, im in enumerate(tiles):
        r, c = divmod(idx, cols)
        canvas[r * h : r * h + im.shape[0], c * w : c * w + im.shape[1]] = im
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), canvas)
    return out
