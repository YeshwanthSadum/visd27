"""Path A: frozen learned detector (YOLO11s or RT-DETR-L) + IoU tracker + heuristic motion gate + fixed relay rules (spec §6.2).

Path A is the only component allowed to decide a relay alarm. It emits CandidateEvents with
`relay_rule` set; the pipeline then fires the relay. Nothing in Path B / HNM feeds back here.
"""
from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .config_loader import PathACfg
from .ingestion import FramePacket
from .schemas import (
    BoundingBox,
    CandidateEvent,
    PhysicsMetrics,
    RelayRule,
    bbox_iou,
    normalize_label,
)

log = logging.getLogger(__name__)

FLOW_MAX_SIDE = 256  # px; optical-flow crops are downscaled to this before Farneback

DetectFn = Callable[[np.ndarray], List[BoundingBox]]
FlowFn = Callable[[Optional[np.ndarray], np.ndarray, BoundingBox], Tuple[float, float]]


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------

def merge_same_label(dets: List[BoundingBox], iou_thr: float = 0.5) -> List[BoundingBox]:
    """Merge overlapping detections of the same label (union box, max confidence)."""
    dets = sorted(dets, key=lambda d: d.confidence, reverse=True)
    merged: List[BoundingBox] = []
    for d in dets:
        for i, m in enumerate(merged):
            if m.label == d.label and bbox_iou(m, d) > iou_thr:
                merged[i] = BoundingBox(
                    x1=min(m.x1, d.x1), y1=min(m.y1, d.y1),
                    x2=max(m.x2, d.x2), y2=max(m.y2, d.y2),
                    confidence=max(m.confidence, d.confidence), label=m.label,
                )
                break
        else:
            merged.append(d)
    return merged


def padded_region(bbox: BoundingBox, shape: Tuple[int, ...], pad_frac: float) -> Tuple[int, int, int, int]:
    h, w = shape[:2]
    bw, bh = bbox.x2 - bbox.x1, bbox.y2 - bbox.y1
    px, py = int(round(bw * pad_frac)), int(round(bh * pad_frac))
    x1, y1 = max(0, bbox.x1 - px), max(0, bbox.y1 - py)
    x2, y2 = min(w, bbox.x2 + px), min(h, bbox.y2 + py)
    return x1, y1, x2, y2


def farneback_flow(prev_bgr: Optional[np.ndarray], cur_bgr: np.ndarray, bbox: BoundingBox) -> Tuple[float, float]:
    """(mean_flow_norm, mean_upward_flow_norm) inside the padded bbox, normalized by bbox diagonal."""
    if prev_bgr is None or prev_bgr.shape != cur_bgr.shape or bbox.diagonal <= 0:
        return 0.0, 0.0
    x1, y1, x2, y2 = padded_region(bbox, cur_bgr.shape, 0.10)
    if x2 - x1 < 8 or y2 - y1 < 8:
        return 0.0, 0.0
    g0 = cv2.cvtColor(prev_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
    g1 = cv2.cvtColor(cur_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
    # Flow normalized by the box diagonal is scale-invariant, so large boxes (e.g. 1080p) are
    # downscaled first: keeps Farneback cost bounded (~ms) instead of hundreds of ms on the CPU.
    s = min(1.0, FLOW_MAX_SIDE / float(max(g0.shape)))
    if s < 1.0:
        size = (max(8, int(g0.shape[1] * s)), max(8, int(g0.shape[0] * s)))
        g0 = cv2.resize(g0, size, interpolation=cv2.INTER_AREA)
        g1 = cv2.resize(g1, size, interpolation=cv2.INTER_AREA)
    flow = cv2.calcOpticalFlowFarneback(g0, g1, None, 0.5, 3, 15, 3, 5, 1.2, 0)
    dx, dy = flow[..., 0], flow[..., 1]
    diag = bbox.diagonal * s
    return float(np.mean(np.hypot(dx, dy)) / diag), float(-np.mean(dy) / diag)


def compute_physics(
    areas: List[float],
    flow_norms: List[float],
    up_norms: List[float],
    cfg: PathACfg,
) -> PhysicsMetrics:
    """Normalized, direction-agnostic physics gate over the in-window track history."""
    n = len(areas)
    if n >= 3:
        k = n // 3
        first, last = areas[:k], areas[n - k:]
        growth = float(np.median(last) / max(1.0, float(np.median(first))))
    else:
        growth = 1.0
    mean_flow = float(np.mean(flow_norms)) if flow_norms else 0.0
    mean_up = float(np.mean(up_norms)) if up_norms else 0.0
    passed = n >= cfg.min_persistence_frames and (
        growth >= cfg.min_area_growth_ratio
        or mean_flow >= cfg.min_flow_norm
        or mean_up >= cfg.min_upward_flow_norm
    )
    return PhysicsMetrics(
        persisted_frames=n,
        area_growth_ratio=growth,
        mean_flow_norm=mean_flow,
        mean_upward_flow_norm=mean_up,
        passed_physics_gate=bool(passed),
    )


# --------------------------------------------------------------------------------------
# Tracker state
# --------------------------------------------------------------------------------------

@dataclass
class HistoryEntry:
    ts: float
    bbox: BoundingBox
    flow_norm: Optional[float]  # None when no previous frame was available
    up_norm: Optional[float]


@dataclass
class TrackState:
    track_id: int
    label: str
    created_ts: float
    last_seen_ts: float
    history: Deque[HistoryEntry] = field(default_factory=deque)
    sustained_since_ts: Optional[float] = None
    relay_rule_emitted: Optional[RelayRule] = None
    pre_alarm_emitted: bool = False

    @property
    def last_bbox(self) -> BoundingBox:
        return self.history[-1].bbox


class PathADetector:
    def __init__(
        self,
        cfg: PathACfg,
        camera_id: str,
        detect_fn: Optional[DetectFn] = None,
        flow_fn: Optional[FlowFn] = None,
        model_path: Optional[str] = None,
    ):
        self.cfg = cfg
        self.camera_id = camera_id
        self.tracks: Dict[int, TrackState] = {}
        self._next_id = 1
        self._flow_fn: FlowFn = flow_fn or farneback_flow
        self._model = None
        if detect_fn is not None:
            self._detect_fn = detect_fn
        else:
            self._load_model(model_path or cfg.model_path)
            self._detect_fn = self.detect_raw

    # ---------------------------- detector ----------------------------
    def _load_model(self, path: str) -> None:
        # Lazy import: tests do not need Ultralytics. Both backends share the same predict() API.
        if self.cfg.detector == "rtdetr":
            from ultralytics import RTDETR as ModelCls
        else:
            from ultralytics import YOLO as ModelCls

        self._model = ModelCls(path)
        mapped = {k: normalize_label(v) for k, v in self._model.names.items()}
        log.info("Path A backend=%s weights=%s classes=%s", self.cfg.detector, path, self._model.names)
        if not any(mapped.values()):
            raise ValueError(
                f"Detector '{self.cfg.detector}' ({path}) has no fire/smoke classes {self._model.names}; "
                "use weights trained on fire/smoke (e.g. D-Fire / FASDD)")
        # Warm-up so CUDA/cuDNN initialisation does not count as a Path A deadline miss on frame 0.
        self._model.predict(np.zeros((self.cfg.imgsz, self.cfg.imgsz, 3), np.uint8), imgsz=self.cfg.imgsz,
                            conf=self.cfg.detect_conf, verbose=False)

    def detect_raw(self, frame_bgr: np.ndarray) -> List[BoundingBox]:
        res = self._model.predict(frame_bgr, conf=self.cfg.detect_conf, imgsz=self.cfg.imgsz, verbose=False)[0]
        out: List[BoundingBox] = []
        names = self._model.names
        if res.boxes is None:
            return out
        for xyxy, conf, cls in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy(), res.boxes.cls.cpu().numpy()):
            label = normalize_label(names[int(cls)])
            if label is None:
                continue
            x1, y1, x2, y2 = (int(round(v)) for v in xyxy)
            out.append(BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2, confidence=float(conf), label=label))
        return out

    # ---------------------------- main entry ----------------------------
    def process_frame(self, packet: FramePacket, prev_packet: Optional[FramePacket]) -> List[CandidateEvent]:
        dets = self._detect_fn(packet.frame_bgr)
        return self.process_detections(dets, packet, prev_packet)

    def process_detections(
        self, dets: List[BoundingBox], packet: FramePacket, prev_packet: Optional[FramePacket]
    ) -> List[CandidateEvent]:
        now = packet.timestamp
        dets = [d for d in dets if d.confidence >= self.cfg.detect_conf]
        dets = merge_same_label(dets, 0.5)
        updated = self._associate(dets, now)
        prev_frame = prev_packet.frame_bgr if prev_packet is not None else None

        events: List[CandidateEvent] = []
        for tid in updated:
            tr = self.tracks[tid]
            fn, un = self._flow_fn(prev_frame, packet.frame_bgr, tr.last_bbox) if prev_frame is not None else (None, None)
            tr.history[-1].flow_norm, tr.history[-1].up_norm = fn, un
            ev = self._evaluate_track(tr, packet)
            if ev is not None:
                events.append(ev)

        self._expire(now)
        return events

    # ---------------------------- association ----------------------------
    def _associate(self, dets: List[BoundingBox], now: float) -> List[int]:
        pairs = []
        for di, d in enumerate(dets):
            for tid, tr in self.tracks.items():
                if tr.label != d.label:
                    continue
                iou = bbox_iou(tr.last_bbox, d)
                if iou >= self.cfg.iou_match_threshold:
                    pairs.append((iou, di, tid))
        pairs.sort(key=lambda p: p[0], reverse=True)
        used_d, used_t, updated = set(), set(), []
        for _, di, tid in pairs:
            if di in used_d or tid in used_t:
                continue
            used_d.add(di)
            used_t.add(tid)
            tr = self.tracks[tid]
            tr.history.append(HistoryEntry(now, dets[di], None, None))
            tr.last_seen_ts = now
            updated.append(tid)
        for di, d in enumerate(dets):
            if di in used_d:
                continue
            tid = self._next_id
            self._next_id += 1
            self.tracks[tid] = TrackState(
                track_id=tid, label=d.label, created_ts=now, last_seen_ts=now,
                history=deque([HistoryEntry(now, d, None, None)]),
            )
            updated.append(tid)
        return updated

    def _expire(self, now: float) -> None:
        dead = [tid for tid, tr in self.tracks.items() if now - tr.last_seen_ts > self.cfg.track_expiry_sec]
        for tid in dead:
            del self.tracks[tid]

    # ---------------------------- scoring / gate / rules ----------------------------
    def _window(self, tr: TrackState, now: float) -> List[HistoryEntry]:
        # Trim history older than the window (keep deque small) and return the in-window entries.
        while tr.history and now - tr.history[0].ts > self.cfg.persistence_window_sec + 1e-6:
            tr.history.popleft()
        return list(tr.history)

    def track_score(self, window: List[HistoryEntry]) -> float:
        confs = sorted((h.bbox.confidence for h in window), reverse=True)[: self.cfg.track_score_top_k]
        return float(np.mean(confs)) if confs else 0.0

    def _evaluate_track(self, tr: TrackState, packet: FramePacket) -> Optional[CandidateEvent]:
        now = packet.timestamp
        win = self._window(tr, now)
        score = self.track_score(win)
        physics = compute_physics(
            [float(h.bbox.area) for h in win],
            [h.flow_norm for h in win if h.flow_norm is not None],
            [h.up_norm for h in win if h.up_norm is not None],
            self.cfg,
        )
        gate = physics.passed_physics_gate
        rr = self.cfg.relay_rules

        # R2 sustain bookkeeping (reset on any gap in qualification).
        if gate and score >= rr.r2_low_conf_score:
            if tr.sustained_since_ts is None:
                tr.sustained_since_ts = now
        else:
            tr.sustained_since_ts = None
        sustained = (now - tr.sustained_since_ts) if tr.sustained_since_ts is not None else 0.0

        rule: Optional[RelayRule] = None
        if gate and score >= rr.r1_high_conf_score:
            rule = RelayRule.R1_HIGH_CONFIDENCE
        elif tr.sustained_since_ts is not None and sustained >= rr.r2_sustain_sec:
            rule = RelayRule.R2_SUSTAINED

        # Per-track debounce: emit only on state transitions.
        if rule is not None and tr.relay_rule_emitted is None:
            tr.relay_rule_emitted = rule
            tr.pre_alarm_emitted = True  # a relay alarm supersedes any later pre-alarm
            return self._make_event(tr, packet, score, physics, rule, sustained, "relay")
        if (
            not tr.pre_alarm_emitted
            and tr.relay_rule_emitted is None
            and gate
            and score >= self.cfg.pre_alarm_score
        ):
            tr.pre_alarm_emitted = True
            return self._make_event(tr, packet, score, physics, None, sustained, "pre")
        return None

    def _make_event(self, tr, packet, score, physics, rule, sustained, kind) -> CandidateEvent:
        return CandidateEvent(
            event_id=f"{self.camera_id}-t{tr.track_id}-f{packet.frame_index}-{kind}",
            track_id=tr.track_id,
            camera_id=self.camera_id,
            timestamp=packet.timestamp,
            frame_index=packet.frame_index,
            bbox=tr.last_bbox,
            track_score=score,
            physics=physics,
            relay_rule=rule,
            sustained_sec=float(sustained),
        )
