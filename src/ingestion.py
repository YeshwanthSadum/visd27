"""Video/RTSP reader, timestamp-based sampler and ring buffer (spec §6.1)."""
from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass
from typing import Iterator, List, Optional, Union

import cv2
import numpy as np


@dataclass
class FramePacket:
    frame_index: int
    timestamp: float  # Video time in seconds
    frame_bgr: np.ndarray


class RingBuffer:
    def __init__(self, maxlen: int):
        self._buf: deque = deque(maxlen=maxlen)

    def push(self, packet: FramePacket) -> None:
        self._buf.append(packet)

    def latest(self) -> Optional[FramePacket]:
        return self._buf[-1] if self._buf else None

    def __len__(self) -> int:
        return len(self._buf)

    def get_at_offsets(self, offsets_sec: List[float]) -> List[FramePacket]:
        """For each offset, the packet whose timestamp is closest to latest.ts + offset.

        Offsets older than the buffered history are skipped (fewer packets returned).
        Duplicates (same packet chosen twice) are collapsed.
        """
        if not self._buf:
            return []
        latest_ts = self._buf[-1].timestamp
        oldest_ts = self._buf[0].timestamp
        out: List[FramePacket] = []
        seen = set()
        for off in offsets_sec:
            target = latest_ts + off
            # Skip offsets that reach further back than the history covers (half-frame slack).
            if target < oldest_ts - 0.5 and len(self._buf) > 0 and off < 0:
                continue
            best = min(self._buf, key=lambda p: abs(p.timestamp - target))
            if best.frame_index not in seen:
                seen.add(best.frame_index)
                out.append(best)
        return out


def _is_valid_fps(fps: float) -> bool:
    return fps is not None and not math.isnan(fps) and 0 < fps < 1000


def stream_video(source: Union[str, int], target_fps: float = 3) -> Iterator[FramePacket]:
    """Decode at source rate, emit packets at ~target_fps using timestamp-based sampling."""
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise IOError(f"Cannot open video source: {source}")
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    use_wall_clock = not _is_valid_fps(src_fps)
    period = 1.0 / float(target_fps)
    next_emit_ts = 0.0
    wall_start = time.time()
    decoded = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if use_wall_clock:
                ts = time.time() - wall_start
            else:
                ts_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
                # Some backends return 0 for POS_MSEC; fall back to frame count / fps.
                ts = ts_ms / 1000.0 if ts_ms and ts_ms > 0 else decoded / src_fps
            decoded += 1
            if ts + 1e-6 >= next_emit_ts:
                yield FramePacket(frame_index=decoded - 1, timestamp=float(ts), frame_bgr=frame)
                # Advance on a fixed grid; skip ahead if the source jumped.
                next_emit_ts += period
                if next_emit_ts < ts:
                    next_emit_ts = ts + period
    finally:
        cap.release()
