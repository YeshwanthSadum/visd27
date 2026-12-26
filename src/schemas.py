"""Pydantic data contracts for VISD27 (spec §5)."""
from __future__ import annotations

import time
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class HazardType(str, Enum):
    SMOKE = "smoke"
    FLAME = "flame"
    STEAM = "steam"
    DUST = "dust"
    EXHAUST = "exhaust"
    GLARE = "glare"
    FOG = "fog"
    OTHER_BENIGN = "other_benign"


# Normalize detector class names to HazardType values.
LABEL_MAP = {"fire": "flame", "flame": "flame", "smoke": "smoke"}


def normalize_label(raw: str) -> Optional[str]:
    """Map a detector class name to 'smoke'/'flame'; None if not a hazard class."""
    return LABEL_MAP.get(str(raw).strip().lower())


class RelayRule(str, Enum):
    R1_HIGH_CONFIDENCE = "R1_HIGH_CONFIDENCE"
    R2_SUSTAINED = "R2_SUSTAINED"


class AlertDecision(str, Enum):
    # Safety function (Path A only)
    RELAY_ALARM = "RELAY_ALARM"
    # Operator notifications (advisory)
    PRE_ALARM_VLM_CONFIRMED = "PRE_ALARM_VLM_CONFIRMED"
    PRE_ALARM_UNVERIFIED = "PRE_ALARM_UNVERIFIED"  # VLM pending, timed out or invalid
    NOTIFICATION_SUPPRESSED_HNM = "NOTIFICATION_SUPPRESSED_HNM"
    NOTIFICATION_DEPRIORITIZED_VLM = "NOTIFICATION_DEPRIORITIZED_VLM"


class VLMStatus(str, Enum):
    PENDING = "pending"
    OK = "ok"
    TIMEOUT = "timeout"
    INVALID_OUTPUT = "invalid_output"
    ERROR = "error"
    DROPPED_STALE = "dropped_stale"
    SKIPPED_COOLDOWN = "skipped_cooldown"  # POC addition: same-label pre-alarm within notifications.cooldown_sec


class BoundingBox(BaseModel):
    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float
    label: str  # Normalized via LABEL_MAP: "smoke" or "flame"

    @property
    def area(self) -> int:
        return max(0, self.x2 - self.x1) * max(0, self.y2 - self.y1)

    @property
    def diagonal(self) -> float:
        return float(((self.x2 - self.x1) ** 2 + (self.y2 - self.y1) ** 2) ** 0.5)

    def as_xyxy(self) -> tuple:
        return (self.x1, self.y1, self.x2, self.y2)


def iou_xyxy(a, b) -> float:
    """IoU of two (x1, y1, x2, y2) tuples."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def bbox_iou(a: BoundingBox, b: BoundingBox) -> float:
    return iou_xyxy(a.as_xyxy(), b.as_xyxy())


class PhysicsMetrics(BaseModel):
    persisted_frames: int
    area_growth_ratio: float  # Robust: median(last third) / median(first third)
    mean_flow_norm: float  # Flow magnitude / bbox diagonal
    mean_upward_flow_norm: float  # (-dy) / bbox diagonal; positive = upward
    passed_physics_gate: bool


class CandidateEvent(BaseModel):
    event_id: str
    track_id: int
    camera_id: str
    timestamp: float = Field(default_factory=time.time)
    frame_index: int
    bbox: BoundingBox  # Latest box
    track_score: float  # Mean of top-k confidences in window
    physics: PhysicsMetrics
    relay_rule: Optional[RelayRule] = None  # Set by Path A only
    sustained_sec: float = 0.0


class VLMVerdict(BaseModel):
    is_hazardous: bool
    hazard_type: HazardType
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning: str
    operator_summary: str


class AlertRecord(BaseModel):
    event_id: str
    track_id: int
    camera_id: str
    timestamp: float
    decision: AlertDecision
    relay_fired: bool  # Copied from Path A; never written by Path B/HNM
    relay_rule: Optional[RelayRule] = None
    candidate: CandidateEvent
    vlm_status: VLMStatus = VLMStatus.PENDING
    vlm_verdict: Optional[VLMVerdict] = None
    vlm_disagrees_with_relay: bool = False
    hnm_matched_id: Optional[str] = None
    hnm_similarity: Optional[float] = None
    crop_image_path: Optional[str] = None
    evidence_image_path: Optional[str] = None
    path_a_latency_ms: float
    vlm_latency_ms: Optional[float] = None
