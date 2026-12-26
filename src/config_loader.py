"""YAML config loader with cross-field validation (spec §4)."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Literal, Optional

import yaml
from pydantic import BaseModel, Field, model_validator

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class IngestionCfg(BaseModel):
    target_fps: float = 3
    ring_buffer_seconds: float = 10

    @property
    def ring_maxlen(self) -> int:
        return max(1, int(round(self.target_fps * self.ring_buffer_seconds)))


class RelayRulesCfg(BaseModel):
    r1_high_conf_score: float = 0.80
    r2_low_conf_score: float = 0.40
    r2_sustain_sec: float = 20.0


DETECTOR_BACKENDS = ("yolo", "rtdetr")


class PathACfg(BaseModel):
    # Detector backend: "yolo" (default, YOLO11s) or "rtdetr" (RT-DETR-L). Both via Ultralytics.
    detector: Literal["yolo", "rtdetr"] = "yolo"
    model_paths: Dict[str, str] = Field(default_factory=lambda: {
        "yolo": "models/firedetect-11s.pt",
        "rtdetr": "models/fire_rtdetr.pt",
    })
    imgsz: int = 640
    detect_conf: float = 0.25
    iou_match_threshold: float = 0.25
    track_expiry_sec: float = 2.0
    persistence_window_sec: float = 3.0
    min_persistence_frames: int = 5
    track_score_top_k: int = 3
    min_area_growth_ratio: float = 1.15
    min_flow_norm: float = 0.010
    min_upward_flow_norm: float = 0.005
    relay_rules: RelayRulesCfg = Field(default_factory=RelayRulesCfg)
    pre_alarm_score: float = 0.25

    @model_validator(mode="after")
    def _check_backend(self) -> "PathACfg":
        if self.detector not in self.model_paths:
            raise ValueError(f"path_a.model_paths has no entry for detector '{self.detector}'")
        return self

    @property
    def model_path(self) -> str:
        """Weights path of the active detector backend."""
        return self.model_paths[self.detector]


class HNMCfg(BaseModel):
    storage_dir: str = "data/hard_negatives"
    embedder_model: str = "ViT-B-32"
    embedder_pretrained: str = "laion2b_s34b_b79k"
    crop_padding_frac: float = 0.05
    similarity_threshold: float = 0.88
    spatial_iou_threshold: float = 0.30
    default_ttl_days: float = 30
    max_entries_per_camera: int = 50
    require_approver: bool = True


class PathBCfg(BaseModel):
    provider: str = "ollama"
    model_name: str = "qwen3-vl:4b-instruct"
    timeout_sec: float = 30
    num_crop_frames: int = 3
    crop_padding_frac: float = 0.50
    crop_max_side_px: int = 512
    context_frame_max_side_px: int = 768
    max_queue: int = 4
    num_ctx: int = 8192  # Ollama context window; 3 crops + context frame exceed the 4096 default
    keep_alive: str = "30m"  # keep the VLM resident between events
    warmup: bool = True  # load the model at worker start so the first event is not a cold start
    site_context: List[str] = Field(default_factory=list)


class NotificationsCfg(BaseModel):
    cooldown_sec: float = 15.0


class RelayMockCfg(BaseModel):
    log_path: str = "data/logs/relay_events.jsonl"


class LogsCfg(BaseModel):
    dir: str = "data/logs"


class AppConfig(BaseModel):
    camera_id: str = "cam01"
    ingestion: IngestionCfg = Field(default_factory=IngestionCfg)
    path_a: PathACfg = Field(default_factory=PathACfg)
    hard_negative_memory: HNMCfg = Field(default_factory=HNMCfg)
    path_b_vlm: PathBCfg = Field(default_factory=PathBCfg)
    notifications: NotificationsCfg = Field(default_factory=NotificationsCfg)
    relay_mock: RelayMockCfg = Field(default_factory=RelayMockCfg)
    logs: LogsCfg = Field(default_factory=LogsCfg)

    @model_validator(mode="after")
    def _cross_validate(self) -> "AppConfig":
        a = self.path_a
        r = a.relay_rules
        if not (r.r1_high_conf_score > r.r2_low_conf_score >= a.pre_alarm_score >= a.detect_conf):
            raise ValueError(
                "Thresholds must satisfy r1_high_conf_score > r2_low_conf_score >= "
                f"pre_alarm_score >= detect_conf (got {r.r1_high_conf_score}, "
                f"{r.r2_low_conf_score}, {a.pre_alarm_score}, {a.detect_conf})"
            )
        max_frames = self.ingestion.target_fps * a.persistence_window_sec
        if a.min_persistence_frames > max_frames:
            raise ValueError(
                f"min_persistence_frames ({a.min_persistence_frames}) exceeds "
                f"target_fps * persistence_window_sec ({max_frames})"
            )
        if self.path_b_vlm.provider == "ollama" and "thinking" in self.path_b_vlm.model_name.lower():
            raise ValueError("Ollama VLM tag must not be a 'thinking' variant (breaks strict JSON)")
        return self

    def resolve(self, rel: str) -> Path:
        """Resolve a config path relative to the project root."""
        p = Path(rel)
        return p if p.is_absolute() else PROJECT_ROOT / p


def load_config(path: Optional[str | Path] = None, detector: Optional[str] = None) -> AppConfig:
    """Load the YAML config.

    Path resolution: `path` argument > $VISD_CONFIG > <project root>/config.yaml.
    `detector` ("yolo" | "rtdetr") overrides path_a.detector (e.g. from a CLI flag).
    """
    path = Path(path or os.environ.get("VISD_CONFIG") or PROJECT_ROOT / "config.yaml")
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if detector:
        data.setdefault("path_a", {})["detector"] = detector
    return AppConfig.model_validate(data)
