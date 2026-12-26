"""Orchestrator (spec §6.6): Path A synchronous, Path B asynchronous and advisory.

Safety structure:
* Only `Pipeline.handle_candidate` touches the relay, and only on the Path A relay branch,
  before any advisory work is queued (INV-1, INV-2).
* The VLM callback is a closure over the AlertStore only; it cannot reach the relay (INV-1, INV-3).
* HNM is consulted only on the pre-alarm branch.
"""
from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional

import cv2

from .config_loader import AppConfig
from .ingestion import FramePacket, RingBuffer, stream_video
from .schemas import (
    AlertDecision,
    AlertRecord,
    BoundingBox,
    CandidateEvent,
    VLMStatus,
    VLMVerdict,
)

log = logging.getLogger(__name__)

SEVERITY_ORDER = {
    AlertDecision.RELAY_ALARM: 0,
    AlertDecision.PRE_ALARM_VLM_CONFIRMED: 1,
    AlertDecision.PRE_ALARM_UNVERIFIED: 2,
    AlertDecision.NOTIFICATION_DEPRIORITIZED_VLM: 3,
    AlertDecision.NOTIFICATION_SUPPRESSED_HNM: 4,
}


def ms_since(t0: float) -> float:
    return (time.perf_counter() - t0) * 1000.0


def crop_region(frame, bbox: BoundingBox, pad_frac: float):
    h, w = frame.shape[:2]
    bw, bh = bbox.x2 - bbox.x1, bbox.y2 - bbox.y1
    px, py = int(round(bw * pad_frac)), int(round(bh * pad_frac))
    x1, y1 = max(0, bbox.x1 - px), max(0, bbox.y1 - py)
    x2, y2 = min(w, bbox.x2 + px), min(h, bbox.y2 + py)
    return frame[y1:max(y1 + 1, y2), x1:max(x1 + 1, x2)]


class AlertStore:
    """Thread-safe store of AlertRecords; appends every publish/update to alerts.jsonl."""

    def __init__(self, log_path: Optional[Path] = None):
        self._lock = threading.RLock()
        self.records: Dict[str, AlertRecord] = {}
        self.log_path = Path(log_path) if log_path else None
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.listeners: List[Callable[[AlertRecord], None]] = []

    def _write(self, kind: str, record: AlertRecord) -> None:
        if self.log_path:
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"kind": kind, "wall_ts": time.time(), **record.model_dump(mode="json")}) + "\n")

    def publish(self, record: AlertRecord) -> None:
        with self._lock:
            self.records[record.event_id] = record
            self._write("publish", record)
        for fn in list(self.listeners):
            fn(record)

    def update(self, record: AlertRecord) -> None:
        with self._lock:
            self.records[record.event_id] = record
            self._write("update", record)
        for fn in list(self.listeners):
            fn(record)

    def get(self, event_id: str) -> Optional[AlertRecord]:
        with self._lock:
            return self.records.get(event_id)

    def sorted_records(self) -> List[AlertRecord]:
        """Relay alarms pinned first (INV-5), then by severity and time."""
        with self._lock:
            recs = list(self.records.values())
        return sorted(recs, key=lambda r: (not r.relay_fired, SEVERITY_ORDER[r.decision], r.timestamp))

    def clear(self) -> None:
        with self._lock:
            self.records.clear()


def make_vlm_callback(alerts: AlertStore):
    """Callback for VLM results. Closes over the AlertStore ONLY: no path to the relay."""

    def on_vlm_result(record: AlertRecord, status: VLMStatus, verdict: Optional[VLMVerdict],
                      latency_ms: Optional[float], evidence_path: Optional[str]) -> None:
        relay_fired_before = record.relay_fired
        record.vlm_status, record.vlm_verdict, record.vlm_latency_ms = status, verdict, latency_ms
        if evidence_path:
            record.evidence_image_path = evidence_path
        if record.decision == AlertDecision.RELAY_ALARM:
            record.vlm_disagrees_with_relay = bool(verdict is not None and not verdict.is_hazardous)
        elif status == VLMStatus.OK and verdict is not None:
            record.decision = (AlertDecision.PRE_ALARM_VLM_CONFIRMED if verdict.is_hazardous
                               else AlertDecision.NOTIFICATION_DEPRIORITIZED_VLM)
        # else: stays PRE_ALARM_UNVERIFIED
        assert record.relay_fired == relay_fired_before  # relay_fired is never modified here
        alerts.update(record)

    return on_vlm_result


class Pipeline:
    def __init__(
        self,
        cfg: AppConfig,
        detector=None,
        hnm=None,
        verifier=None,
        relay=None,
        vlm_worker=None,
        alerts: Optional[AlertStore] = None,
        enable_vlm: bool = True,
        enable_hnm: bool = True,
    ):
        self.cfg = cfg
        self.camera_id = cfg.camera_id
        self.log_dir = cfg.resolve(cfg.logs.dir)
        self.crops_dir = self.log_dir / "crops"
        self.evidence_dir = self.log_dir / "evidence"
        self.crops_dir.mkdir(parents=True, exist_ok=True)
        self.evidence_dir.mkdir(parents=True, exist_ok=True)
        self.alerts = alerts or AlertStore(self.log_dir / "alerts.jsonl")
        self.site_context: List[str] = list(cfg.path_b_vlm.site_context)
        self.site_context_version = 1
        self.site_context_author = "config.yaml"
        self._last_notify_ts: Optional[float] = None
        self._prealarm_last_ts: Dict[tuple, float] = {}  # (camera, label) -> last VLM-checked pre-alarm ts
        self.deadline_misses = 0
        self.path_a_ms: List[float] = []

        if relay is None:
            from .relay_mock import HardwareRelayMock

            relay = HardwareRelayMock(cfg.resolve(cfg.relay_mock.log_path))
        self.relay = relay

        if detector is None:
            from .path_a_detector import PathADetector

            detector = PathADetector(cfg.path_a, self.camera_id, model_path=str(cfg.resolve(cfg.path_a.model_path)))
        self.detector = detector

        if hnm is None and enable_hnm:
            from .hard_negative_memory import HardNegativeMemory

            hnm = HardNegativeMemory(cfg.hard_negative_memory, cfg.resolve(cfg.hard_negative_memory.storage_dir),
                                     self.log_dir)
        self.hnm = hnm

        if vlm_worker is None and enable_vlm:
            from functools import partial

            from .path_b_vlm import PathBVLMVerifier, build_evidence
            from .vlm_worker import VLMWorker

            verifier_is_real = verifier is None
            verifier = verifier or PathBVLMVerifier(cfg.path_b_vlm)
            vlm_worker = VLMWorker(
                verifier,
                lambda frames, bbox, eid: build_evidence(frames, bbox, eid, cfg.path_b_vlm, self.evidence_dir),
                lambda: list(self.site_context),
                make_vlm_callback(self.alerts),
                max_queue=cfg.path_b_vlm.max_queue,
                warmup=cfg.path_b_vlm.warmup and verifier_is_real,
            )
        self.vlm_worker = vlm_worker

    # ----------------------------- site context -----------------------------
    def set_site_context(self, lines: List[str], author: str) -> int:
        self.site_context = [l.strip() for l in lines if l and l.strip()]
        self.site_context_version += 1
        self.site_context_author = author or "unknown"
        return self.site_context_version

    # ----------------------------- helpers -----------------------------
    def save_full_res_crop(self, packet: FramePacket, bbox: BoundingBox, event_id: str) -> str:
        crop = crop_region(packet.frame_bgr, bbox, self.cfg.hard_negative_memory.crop_padding_frac)
        path = self.crops_dir / f"{event_id}.jpg"
        cv2.imwrite(str(path), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
        return str(path)

    def _tight_crop_rgb(self, packet: FramePacket, bbox: BoundingBox):
        crop = crop_region(packet.frame_bgr, bbox, self.cfg.hard_negative_memory.crop_padding_frac)
        return crop[..., ::-1].copy()

    def _notify(self, record: AlertRecord) -> None:
        """Operator ping with cooldown. Never applies to the relay; records are always stored."""
        now = record.timestamp
        cd = self.cfg.notifications.cooldown_sec
        if self._last_notify_ts is None or now - self._last_notify_ts >= cd or record.relay_fired:
            self._last_notify_ts = now
            log.info("NOTIFY %s %s track=%d", record.decision.value, record.event_id, record.track_id)

    def _base(self, c: CandidateEvent) -> dict:
        return dict(event_id=c.event_id, track_id=c.track_id, camera_id=c.camera_id,
                    timestamp=c.timestamp, candidate=c)

    # ----------------------------- core -----------------------------
    def handle_candidate(self, candidate: CandidateEvent, ring_buffer: RingBuffer) -> AlertRecord:
        t0 = time.perf_counter()
        latest = ring_buffer.latest()
        crop_path = self.save_full_res_crop(latest, candidate.bbox, candidate.event_id)

        # ---------------- Safety function (Path A only, synchronous) ----------------
        if candidate.relay_rule is not None:
            record = AlertRecord(**self._base(candidate), decision=AlertDecision.RELAY_ALARM,
                                 relay_fired=True, relay_rule=candidate.relay_rule,
                                 crop_image_path=crop_path, path_a_latency_ms=ms_since(t0))
            self.relay.trigger_relay(record)  # INV-2: before any Path B / HNM work
            self.alerts.publish(record)  # INV-5: always shown as an alarm
            self._notify(record)
            if self.vlm_worker is not None:  # advisory enrichment only
                self.vlm_worker.submit(record, ring_buffer.get_at_offsets([-2, -1, 0]))
            return record

        # ---------------- Operator pre-alarm (advisory) ----------------
        if self.hnm is not None:
            matched, hnm_id, sim = self.hnm.is_known_false_alarm(
                self._tight_crop_rgb(latest, candidate.bbox), candidate.bbox, candidate.camera_id)
            if matched:
                record = AlertRecord(**self._base(candidate), decision=AlertDecision.NOTIFICATION_SUPPRESSED_HNM,
                                     relay_fired=False, hnm_matched_id=hnm_id, hnm_similarity=sim,
                                     crop_image_path=crop_path, path_a_latency_ms=ms_since(t0))
                self.alerts.publish(record)  # recorded and visible (collapsed), not deleted
                return record

        record = AlertRecord(**self._base(candidate), decision=AlertDecision.PRE_ALARM_UNVERIFIED,
                             relay_fired=False, crop_image_path=crop_path, path_a_latency_ms=ms_since(t0))
        # Notification cooldown (pre-alarms only, never the relay): detectors such as RT-DETR split one
        # fire into many instance tracks. Every record stays visible, but a new same-label pre-alarm
        # within cooldown_sec gets no VLM call and no ping.
        key = (candidate.camera_id, candidate.bbox.label)
        last = self._prealarm_last_ts.get(key)
        if last is not None and candidate.timestamp - last < self.cfg.notifications.cooldown_sec:
            record.vlm_status = VLMStatus.SKIPPED_COOLDOWN
            self.alerts.publish(record)
            return record
        self._prealarm_last_ts[key] = candidate.timestamp
        self.alerts.publish(record)  # operator sees it immediately
        self._notify(record)
        if self.vlm_worker is not None:
            self.vlm_worker.submit(record, ring_buffer.get_at_offsets([-2, -1, 0]))
        return record

    def process_packet(self, packet: FramePacket, prev: Optional[FramePacket], ring: RingBuffer) -> List[AlertRecord]:
        ring.push(packet)
        t0 = time.perf_counter()
        candidates = self.detector.process_frame(packet, prev)
        out = [self.handle_candidate(c, ring) for c in candidates]
        ms = ms_since(t0)
        self.path_a_ms.append(ms)
        budget = 1000.0 / self.cfg.ingestion.target_fps
        if ms > budget:
            self.deadline_misses += 1
            log.warning("Path A deadline miss: %.0f ms > %.0f ms (frame %d)", ms, budget, packet.frame_index)
        return out

    def run(self, source, on_frame: Optional[Callable[[FramePacket, List[AlertRecord]], None]] = None,
            packets: Optional[Iterable[FramePacket]] = None, realtime: bool = False) -> List[AlertRecord]:
        """Process a whole video (or an iterable of packets). Path A never waits on the VLM."""
        ring = RingBuffer(self.cfg.ingestion.ring_maxlen)
        prev: Optional[FramePacket] = None
        produced: List[AlertRecord] = []
        src = packets if packets is not None else stream_video(source, self.cfg.ingestion.target_fps)
        wall0, vid0 = time.perf_counter(), None
        for pkt in src:
            if realtime:
                vid0 = pkt.timestamp if vid0 is None else vid0
                lag = (pkt.timestamp - vid0) - (time.perf_counter() - wall0)
                if lag > 0:
                    time.sleep(lag)
            recs = self.process_packet(pkt, prev, ring)
            produced.extend(recs)
            if on_frame is not None:
                on_frame(pkt, recs)
            prev = pkt
        return produced

    def close(self) -> None:
        if self.vlm_worker is not None:
            self.vlm_worker.stop()
