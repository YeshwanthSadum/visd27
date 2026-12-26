import json

import pytest

from src.relay_mock import HardwareRelayMock
from src.schemas import AlertDecision, AlertRecord, RelayRule
from tests.test_safety_invariant import candidate


def relay_record(eid, rule=RelayRule.R1_HIGH_CONFIDENCE):
    c = candidate(eid, rule=rule)
    return AlertRecord(event_id=eid, track_id=c.track_id, camera_id="cam01", timestamp=c.timestamp,
                       decision=AlertDecision.RELAY_ALARM, relay_fired=True, relay_rule=rule, candidate=c,
                       path_a_latency_ms=1.0)


def test_latches_until_reset(tmp_path):
    relay = HardwareRelayMock(tmp_path / "relay.jsonl")
    relay.trigger_relay(relay_record("a"))
    assert relay.asserted and relay.first_event_id == "a"
    relay.trigger_relay(relay_record("b", RelayRule.R2_SUSTAINED))
    assert relay.asserted and relay.first_event_id == "a"  # INV-4: no re-arm, no cooldown
    rows = [json.loads(l) for l in (tmp_path / "relay.jsonl").read_text().splitlines()]
    assert [r["status"] for r in rows] == ["asserted", "already_asserted"]
    relay.reset("op1")
    assert not relay.asserted
    relay.trigger_relay(relay_record("c"))  # immediately re-triggerable after reset (no cooldown)
    assert relay.asserted and relay.first_event_id == "c"


def test_rejects_records_without_relay_rule(tmp_path):
    relay = HardwareRelayMock(tmp_path / "relay.jsonl")
    rec = relay_record("a")
    rec.relay_rule = None
    with pytest.raises(ValueError):
        relay.trigger_relay(rec)
    assert not relay.asserted


def test_reset_requires_operator(tmp_path):
    relay = HardwareRelayMock(tmp_path / "relay.jsonl")
    relay.trigger_relay(relay_record("a"))
    with pytest.raises(ValueError):
        relay.reset("")
    assert relay.asserted
