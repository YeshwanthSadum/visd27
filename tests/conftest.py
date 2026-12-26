import numpy as np
import pytest

from src.config_loader import AppConfig, load_config
from src.ingestion import FramePacket
from src.schemas import BoundingBox


@pytest.fixture
def cfg() -> AppConfig:
    return load_config()


def make_box(x1, y1, x2, y2, conf=0.9, label="smoke") -> BoundingBox:
    return BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2, confidence=conf, label=label)


def make_packet(i: int, fps: float = 3.0, frame=None) -> FramePacket:
    if frame is None:
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
    return FramePacket(frame_index=i, timestamp=i / fps, frame_bgr=frame)


def const_flow(flow=0.0, up=0.0):
    def _fn(prev, cur, bbox):
        return flow, up
    return _fn
