import numpy as np

from src.path_a_detector import PathADetector, compute_physics, farneback_flow
from tests.conftest import const_flow, make_box, make_packet


def run_track(det, boxes):
    """Feed one box per frame; return (all events, last physics via a fresh evaluation)."""
    events, prev = [], None
    for i, b in enumerate(boxes):
        pkt = make_packet(i)
        events += det.process_detections([b] if b is not None else [], pkt, prev)
        prev = pkt
    return events


def test_static_box_fails_gate(cfg):
    det = PathADetector(cfg.path_a, "cam01", detect_fn=lambda f: [], flow_fn=const_flow(0.0, 0.0))
    events = run_track(det, [make_box(100, 100, 200, 200, conf=0.95)] * 12)
    assert events == []
    m = compute_physics([10000.0] * 9, [0.0] * 8, [0.0] * 8, cfg.path_a)
    assert m.persisted_frames == 9 and not m.passed_physics_gate
    assert abs(m.area_growth_ratio - 1.0) < 1e-9


def test_single_frame_jitter_fails_growth(cfg):
    # One huge outlier frame in the last third must not pass the median-based growth test.
    areas = [10000.0] * 8 + [40000.0]
    m = compute_physics(areas, [0.0] * 8, [0.0] * 8, cfg.path_a)
    assert m.area_growth_ratio < cfg.path_a.min_area_growth_ratio
    assert not m.passed_physics_gate
    # Same through the tracker: a static box with one jittery frame emits nothing.
    det = PathADetector(cfg.path_a, "cam01", detect_fn=lambda f: [], flow_fn=const_flow(0.0, 0.0))
    boxes = [make_box(100, 100, 200, 200)] * 8 + [make_box(80, 80, 230, 230)] + [make_box(100, 100, 200, 200)] * 3
    assert run_track(det, boxes) == []


def test_genuine_growth_passes(cfg):
    areas = [10000.0, 10500, 11000, 12000, 13000, 14000, 15000, 16500, 18000]
    m = compute_physics(areas, [0.0] * 8, [0.0] * 8, cfg.path_a)
    assert m.area_growth_ratio >= cfg.path_a.min_area_growth_ratio and m.passed_physics_gate


def test_lateral_smoke_passes_via_flow_norm(cfg):
    # Pure sideways motion: no upward component, no growth, but normalized flow above threshold.
    m = compute_physics([10000.0] * 9, [0.03] * 8, [0.0] * 8, cfg.path_a)
    assert m.mean_upward_flow_norm == 0.0
    assert m.passed_physics_gate


def test_insufficient_persistence_fails(cfg):
    m = compute_physics([10000.0, 20000.0, 30000.0], [0.5] * 3, [0.5] * 3, cfg.path_a)
    assert not m.passed_physics_gate


def _textured_frame(shift_x: int) -> np.ndarray:
    rng = np.random.default_rng(0)
    tex = (rng.random((480, 800)) * 255).astype(np.uint8)
    import cv2

    tex = cv2.GaussianBlur(tex, (7, 7), 2)
    frame = np.zeros((480, 640), np.uint8)
    frame[:, :] = tex[:, 80 - shift_x: 720 - shift_x]
    return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)


def test_farneback_lateral_motion_detected():
    box = make_box(200, 150, 400, 330)
    f0, f1 = _textured_frame(0), _textured_frame(6)  # 6 px to the right
    flow, up = farneback_flow(f0, f1, box)
    assert flow >= 0.010, flow  # 6 / ~269 diag ≈ 0.022
    assert abs(up) < 0.005, up  # direction-agnostic: little vertical component
    still, _ = farneback_flow(f0, f0.copy(), box)
    assert still < 0.002
