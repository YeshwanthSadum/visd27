import ast
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import numpy as np
import pytest

from src.ingestion import FramePacket, RingBuffer
from src.path_b_vlm import PathBVLMVerifier
from src.pipeline import Pipeline
from src.relay_mock import HardwareRelayMock
from src.schemas import (
    AlertDecision, CandidateEvent, PhysicsMetrics, RelayRule, VLMStatus,
)
from tests.conftest import make_box

SRC = Path(__file__).resolve().parent.parent / "src"


def candidate(event_id="e1", track_id=1, rule=RelayRule.R1_HIGH_CONFIDENCE, ts=10.0):
    return CandidateEvent(
        event_id=event_id, track_id=track_id, camera_id="cam01", timestamp=ts, frame_index=int(ts * 3),
        bbox=make_box(200, 150, 360, 300, conf=0.9), track_score=0.9,
        physics=PhysicsMetrics(persisted_frames=9, area_growth_ratio=1.3, mean_flow_norm=0.02,
                               mean_upward_flow_norm=0.01, passed_physics_gate=True),
        relay_rule=rule,
    )


def ring_with_frames(n=9):
    ring = RingBuffer(30)
    rng = np.random.default_rng(0)
    for i in range(n):
        ring.push(FramePacket(i, i / 3.0, (rng.random((480, 640, 3)) * 255).astype(np.uint8)))
    return ring


def verdict_json(hazard: bool):
    return json.dumps({"is_hazardous": hazard, "hazard_type": "smoke" if hazard else "steam",
                       "confidence": 0.9, "reasoning": "r", "operator_summary": "s"})


def chat_returning(content):
    def chat(**kw):
        return SimpleNamespace(message=SimpleNamespace(content=content))
    return chat


def chat_raising(exc):
    def chat(**kw):
        raise exc
    return chat


def build_pipeline(cfg, tmp_path, chat_fn, hnm=None):
    cfg = cfg.model_copy(deep=True)
    cfg.logs.dir = str(tmp_path / "logs")
    relay = HardwareRelayMock(tmp_path / "logs" / "relay.jsonl")
    p = Pipeline(cfg, detector=MagicMock(), hnm=hnm, relay=relay,
                 verifier=PathBVLMVerifier(cfg.path_b_vlm, chat_fn=chat_fn), enable_hnm=hnm is not None)
    return p, relay


VLM_BEHAVIOURS = {
    "not_hazardous": (chat_returning(verdict_json(False)), VLMStatus.OK),
    "timeout": (chat_raising(httpx.ReadTimeout("slow")), VLMStatus.TIMEOUT),
    "raises": (chat_raising(RuntimeError("boom")), VLMStatus.ERROR),
    "invalid_json": (chat_returning("I think it's steam, not JSON"), VLMStatus.INVALID_OUTPUT),
    "schema_violation": (chat_returning('{"is_hazardous": "maybe"}'), VLMStatus.INVALID_OUTPUT),
}


@pytest.mark.parametrize("rule", list(RelayRule))
@pytest.mark.parametrize("behaviour", list(VLM_BEHAVIOURS))
def test_relay_fires_regardless_of_vlm(cfg, tmp_path, behaviour, rule):
    chat_fn, expected_status = VLM_BEHAVIOURS[behaviour]
    p, relay = build_pipeline(cfg, tmp_path, chat_fn)
    try:
        rec = p.handle_candidate(candidate(rule=rule), ring_with_frames())
        assert rec.relay_fired and relay.asserted  # immediately, before VLM returns
        assert p.vlm_worker.wait_idle(10)
        rec = p.alerts.get("e1")
        assert rec.vlm_status == expected_status
        assert rec.relay_fired is True and rec.decision == AlertDecision.RELAY_ALARM  # INV-1, INV-3
        assert relay.asserted
        assert rec.vlm_disagrees_with_relay == (behaviour == "not_hazardous")  # INV-5 annotation
    finally:
        p.close()


def test_trigger_before_vlm_submit(cfg, tmp_path):
    manager = MagicMock()
    relay, worker = manager.relay, manager.worker
    hnm = manager.hnm
    p = Pipeline(cfg.model_copy(update={"logs": cfg.logs.model_copy(update={"dir": str(tmp_path)})}),
                 detector=MagicMock(), hnm=hnm, relay=relay, vlm_worker=worker)
    p.handle_candidate(candidate(), ring_with_frames())
    names = [c[0] for c in manager.mock_calls]
    assert names.index("relay.trigger_relay") < names.index("worker.submit")  # INV-2
    assert not any(n.startswith("hnm.") for n in names)  # HNM not consulted on relay branch


def test_hnm_match_cannot_suppress_relay(cfg, tmp_path):
    hnm = MagicMock()
    hnm.is_known_false_alarm.return_value = (True, "hn1", 0.99)
    p, relay = build_pipeline(cfg, tmp_path, chat_returning(verdict_json(False)), hnm=hnm)
    try:
        rec = p.handle_candidate(candidate(), ring_with_frames())
        assert rec.decision == AlertDecision.RELAY_ALARM and rec.relay_fired and relay.asserted
        hnm.is_known_false_alarm.assert_not_called()
        # The same HNM *does* suppress a pre-alarm notification.
        rec2 = p.handle_candidate(candidate("e2", track_id=2, rule=None), ring_with_frames())
        assert rec2.decision == AlertDecision.NOTIFICATION_SUPPRESSED_HNM and not rec2.relay_fired
    finally:
        p.close()


def test_pre_alarm_hazardous_vlm_does_not_fire_relay(cfg, tmp_path):
    p, relay = build_pipeline(cfg, tmp_path, chat_returning(verdict_json(True)))
    try:
        rec = p.handle_candidate(candidate(rule=None), ring_with_frames())
        assert rec.decision == AlertDecision.PRE_ALARM_UNVERIFIED  # shown immediately
        assert p.vlm_worker.wait_idle(10)
        rec = p.alerts.get("e1")
        assert rec.decision == AlertDecision.PRE_ALARM_VLM_CONFIRMED
        assert rec.relay_fired is False and not relay.asserted  # INV-1
        assert rec.evidence_image_path and Path(rec.evidence_image_path).exists()
    finally:
        p.close()


@pytest.mark.parametrize("behaviour", ["timeout", "raises", "invalid_json"])
def test_pre_alarm_stays_unverified_on_vlm_failure(cfg, tmp_path, behaviour):
    p, relay = build_pipeline(cfg, tmp_path, VLM_BEHAVIOURS[behaviour][0])
    try:
        p.handle_candidate(candidate(rule=None), ring_with_frames())
        assert p.vlm_worker.wait_idle(10)
        rec = p.alerts.get("e1")
        assert rec.decision == AlertDecision.PRE_ALARM_UNVERIFIED and rec.vlm_verdict is None
        assert not relay.asserted
    finally:
        p.close()


def test_relay_alarms_pinned_first(cfg, tmp_path):
    p, _ = build_pipeline(cfg, tmp_path, chat_returning(verdict_json(True)))
    try:
        p.handle_candidate(candidate("pre", 1, None, ts=1.0), ring_with_frames())
        p.handle_candidate(candidate("relay", 2, RelayRule.R2_SUSTAINED, ts=5.0), ring_with_frames())
        p.vlm_worker.wait_idle(10)
        assert p.alerts.sorted_records()[0].event_id == "relay"
    finally:
        p.close()


def _imported_modules(path: Path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            mods.add(node.module or "")
            mods.update(a.name for a in node.names)
    return mods


@pytest.mark.parametrize("module", ["path_b_vlm.py", "hard_negative_memory.py", "vlm_worker.py"])
def test_advisory_modules_do_not_import_relay(module):
    mods = _imported_modules(SRC / module)
    assert not any("relay_mock" in m or m == "HardwareRelayMock" or m == "pipeline" or m.endswith(".pipeline")
                   for m in mods), mods
    assert "trigger_relay" not in (SRC / module).read_text(encoding="utf-8")


def test_prealarm_cooldown_skips_vlm_but_never_relay(cfg, tmp_path):
    p, relay = build_pipeline(cfg, tmp_path, chat_returning(verdict_json(True)))
    try:
        ring = ring_with_frames()
        p.handle_candidate(candidate("pre1", 1, None, ts=1.0), ring)
        r2 = p.handle_candidate(candidate("pre2", 2, None, ts=5.0), ring)  # same label, inside cooldown
        assert r2.vlm_status == VLMStatus.SKIPPED_COOLDOWN
        assert r2.decision == AlertDecision.PRE_ALARM_UNVERIFIED and p.alerts.get("pre2") is not None  # still visible
        r3 = p.handle_candidate(candidate("relay", 3, RelayRule.R1_HIGH_CONFIDENCE, ts=6.0), ring)
        assert r3.relay_fired and relay.asserted  # cooldown never touches the relay
        r4 = p.handle_candidate(candidate("pre4", 4, None, ts=1.0 + cfg.notifications.cooldown_sec + 0.1), ring)
        assert p.vlm_worker.wait_idle(10)
        assert p.alerts.get("pre1").vlm_status == VLMStatus.OK
        assert p.alerts.get("relay").vlm_status == VLMStatus.OK  # relay alarms always get the advisory check
        assert p.alerts.get("pre4").vlm_status == VLMStatus.OK  # cooldown expired
        assert p.alerts.get("pre2").vlm_status == VLMStatus.SKIPPED_COOLDOWN
    finally:
        p.close()
