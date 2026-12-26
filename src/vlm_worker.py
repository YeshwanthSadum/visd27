"""Background VLM worker (spec §6.6): bounded queue, drop-oldest, one request per track.

The worker never sees the relay. Results are delivered through a callback that may only
annotate the advisory fields of an AlertRecord.
"""
from __future__ import annotations

import logging
import threading
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Deque, List, Optional, Set, Tuple

from .ingestion import FramePacket
from .schemas import AlertDecision, AlertRecord, VLMStatus, VLMVerdict

log = logging.getLogger(__name__)

# (record, status, verdict, latency_ms, evidence_path)
ResultCallback = Callable[[AlertRecord, VLMStatus, Optional[VLMVerdict], Optional[float], Optional[str]], None]


@dataclass
class _Job:
    record: AlertRecord
    frames: List[FramePacket]
    is_relay: bool

    @property
    def track_key(self) -> Tuple[str, int]:
        return (self.record.camera_id, self.record.track_id)


class VLMWorker:
    def __init__(self, verifier, build_evidence_fn, site_context_fn: Callable[[], List[str]],
                 on_result: ResultCallback, max_queue: int = 4, evidence_dir: Optional[Path] = None,
                 warmup: bool = False):
        self.verifier = verifier
        self.build_evidence_fn = build_evidence_fn  # (frames, bbox, event_id) -> (images, path)
        self.site_context_fn = site_context_fn
        self.on_result = on_result
        self.max_queue = max(1, int(max_queue))
        self._q: Deque[_Job] = deque()
        self._cv = threading.Condition()
        self._inflight: Set[Tuple[str, int]] = set()
        self._has_verdict: Set[Tuple[str, int]] = set()
        self._busy = warmup  # wait_idle() also waits for the warm-up
        self._warmup = warmup
        self._stop = False
        self._thread = threading.Thread(target=self._run, name="vlm-worker", daemon=True)
        self._thread.start()

    # ----------------------------- producer side -----------------------------
    def submit(self, record: AlertRecord, frames: List[FramePacket]) -> bool:
        """Queue advisory verification. Never blocks Path A. Returns False if skipped."""
        is_relay = record.decision == AlertDecision.RELAY_ALARM
        job = _Job(record, list(frames), is_relay)
        dropped: Optional[_Job] = None
        with self._cv:
            key = job.track_key
            pending_same_track = any(j.track_key == key for j in self._q)
            if not is_relay and (key in self._has_verdict or key in self._inflight or pending_same_track):
                return False
            if len(self._q) >= self.max_queue:
                dropped = self._q.popleft()  # oldest pending is stale
            self._q.append(job)
            self._cv.notify()
        if dropped is not None:
            self._deliver(dropped.record, VLMStatus.DROPPED_STALE, None, None, None)
        return True

    # ----------------------------- consumer side -----------------------------
    def _next_job(self) -> Optional[_Job]:
        # At most one in-flight request per track: pick the oldest job whose track is idle.
        for i, j in enumerate(self._q):
            if j.track_key not in self._inflight:
                del self._q[i]
                return j
        return None

    def _run(self) -> None:
        if self._warmup and hasattr(self.verifier, "warmup"):
            self.verifier.warmup()  # jobs queue up meanwhile; Path A is never blocked
        with self._cv:
            self._busy = False
            self._cv.notify_all()
        while True:
            with self._cv:
                job = None
                while not self._stop:
                    job = self._next_job()
                    if job is not None:
                        break
                    self._cv.wait(timeout=0.5)
                if self._stop and job is None:
                    return
                self._inflight.add(job.track_key)
                self._busy = True
            status, verdict, ms, ev_path = VLMStatus.ERROR, None, None, None
            try:
                images, ev_path = self.build_evidence_fn(job.frames, job.record.candidate.bbox, job.record.event_id)
                status, verdict, ms = self.verifier.verify(images, job.record.candidate, self.site_context_fn())
            except Exception as e:  # INV-3: any failure only marks the notification
                log.exception("VLM job failed for %s: %r", job.record.event_id, e)
                status = VLMStatus.ERROR
            with self._cv:
                self._inflight.discard(job.track_key)
                if status == VLMStatus.OK:
                    self._has_verdict.add(job.track_key)
            self._deliver(job.record, status, verdict, ms, ev_path)
            with self._cv:
                self._busy = False
                self._cv.notify_all()

    def _deliver(self, record, status, verdict, ms, ev_path) -> None:
        try:
            self.on_result(record, status, verdict, ms, ev_path)
        except Exception:
            log.exception("VLM result callback failed for %s", record.event_id)

    # ----------------------------- lifecycle -----------------------------
    def pending(self) -> int:
        with self._cv:
            return len(self._q) + (1 if self._busy else 0)

    def wait_idle(self, timeout: Optional[float] = None) -> bool:
        with self._cv:
            return self._cv.wait_for(lambda: not self._q and not self._busy, timeout=timeout)

    def stop(self) -> None:
        with self._cv:
            self._stop = True
            self._cv.notify_all()
        self._thread.join(timeout=5)
