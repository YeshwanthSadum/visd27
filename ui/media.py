"""Browser-friendly media helpers for the dashboard: probe, thumbnail and H.264 preview.

Browsers cannot play most CCTV containers (.avi with XviD/MJPEG), so previews are transcoded once
to H.264 MP4 with the ffmpeg binary bundled by imageio-ffmpeg and cached by (path, mtime, size).
"""
from __future__ import annotations

import hashlib
import logging
import subprocess
import threading
from pathlib import Path
from typing import Dict, Optional

import cv2

log = logging.getLogger("media")
_locks: Dict[str, threading.Lock] = {}
_locks_guard = threading.Lock()
_probe_cache: Dict[str, dict] = {}


def _key(src: Path) -> str:
    st = src.stat()
    return hashlib.sha1(f"{src.resolve()}|{st.st_mtime_ns}|{st.st_size}".encode()).hexdigest()[:16]


def _lock_for(key: str) -> threading.Lock:
    with _locks_guard:
        return _locks.setdefault(key, threading.Lock())


def probe(src: Path) -> dict:
    """Duration (s), fps and frame size; cached per file version."""
    k = _key(src)
    if k not in _probe_cache:
        cap = cv2.VideoCapture(str(src))
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        _probe_cache[k] = {"duration_sec": round(n / fps, 1) if fps > 0 else None,
                           "fps": round(fps, 1) if fps else None, "width": w, "height": h}
    return _probe_cache[k]


def thumbnail(src: Path, cache_dir: Path, at_frac: float = 0.3, width: int = 320) -> Path:
    """JPEG of one frame ~30% into the clip (start frames are often black or static)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    out = cache_dir / f"{_key(src)}.jpg"
    if out.exists():
        return out
    with _lock_for(str(out)):
        if out.exists():
            return out
        cap = cv2.VideoCapture(str(src))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if n > 1:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(n * at_frac))
        ok, frame = cap.read()
        if not ok:  # some codecs cannot seek: fall back to the first frame
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = cap.read()
        cap.release()
        if not ok:
            raise ValueError(f"cannot decode {src.name}")
        h, w = frame.shape[:2]
        frame = cv2.resize(frame, (width, max(1, int(h * width / w))))
        tmp = out.with_suffix(".tmp.jpg")
        cv2.imwrite(str(tmp), frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
        tmp.replace(out)
    return out


def preview_mp4(src: Path, cache_dir: Path, timeout: float = 180.0) -> Path:
    """H.264/AAC-free MP4 with faststart so the browser <video> element can play and seek it."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    if src.suffix.lower() == ".mp4" and _is_h264(src):
        return src  # already playable
    out = cache_dir / f"{_key(src)}.mp4"
    if out.exists():
        return out
    with _lock_for(str(out)):
        if out.exists():
            return out
        import imageio_ffmpeg

        tmp = out.with_suffix(".part.mp4")
        cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(src), "-an",
               "-c:v", "libx264", "-preset", "veryfast", "-crf", "26", "-pix_fmt", "yuv420p",
               "-vf", "scale='trunc(min(1280,iw)/2)*2':-2", "-movflags", "+faststart", str(tmp)]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        if r.returncode != 0 or not tmp.exists():
            raise RuntimeError(f"preview transcode failed: {r.stderr.strip()[-300:]}")
        tmp.replace(out)
    return out


def _is_h264(src: Path) -> bool:
    cap = cv2.VideoCapture(str(src))
    fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
    cap.release()
    code = "".join(chr((fourcc >> (8 * i)) & 0xFF) for i in range(4)).lower()
    return code in ("avc1", "h264", "x264")
