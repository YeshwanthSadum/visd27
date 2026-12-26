import cv2
import numpy as np
import pytest

from src.hard_negative_memory import HardNegativeMemory, HNMRejected
from src.schemas import RelayRule
from tests.conftest import make_box


def fake_embed(crop_rgb):
    g = cv2.resize(cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2GRAY), (16, 16), interpolation=cv2.INTER_AREA)
    v = g.astype(np.float32).ravel()
    return v - v.mean()


def crop(seed):
    rng = np.random.default_rng(seed)
    return (rng.random((120, 100, 3)) * 255).astype(np.uint8)


class Clock:
    def __init__(self):
        self.t = 1_000_000.0

    def __call__(self):
        return self.t


@pytest.fixture
def hnm_factory(cfg, tmp_path):
    def _make(**overrides):
        c = cfg.hard_negative_memory.model_copy(update=overrides)
        clock = Clock()
        return HardNegativeMemory(c, tmp_path / "hn", tmp_path / "logs", embed_fn=fake_embed, clock=clock), clock
    return _make


BOX = make_box(100, 100, 200, 220)


def test_identical_crop_suppressed(hnm_factory, tmp_path):
    hnm, _ = hnm_factory()
    c = crop(1)
    eid = hnm.add_false_alarm(c, BOX, "cam01", "steam vent", "alice", "bob")
    matched, mid, sim = hnm.is_known_false_alarm(c, BOX, "cam01")
    assert matched and mid == eid and sim > 0.99
    assert (tmp_path / "logs" / "hnm_suppressions.jsonl").read_text().count(eid) == 1


def test_different_crop_or_camera_or_position_not_suppressed(hnm_factory):
    hnm, _ = hnm_factory()
    c = crop(1)
    hnm.add_false_alarm(c, BOX, "cam01", "steam vent", "alice", "bob")
    assert not hnm.is_known_false_alarm(crop(2), BOX, "cam01")[0]
    assert not hnm.is_known_false_alarm(c, BOX, "cam02")[0]
    assert not hnm.is_known_false_alarm(c, make_box(400, 300, 500, 420), "cam01")[0]


def test_expired_entry_does_not_suppress(hnm_factory, cfg):
    hnm, clock = hnm_factory()
    c = crop(1)
    hnm.add_false_alarm(c, BOX, "cam01", "steam", "alice", "bob")
    clock.t += cfg.hard_negative_memory.default_ttl_days * 86400 + 1
    assert not hnm.is_known_false_alarm(c, BOX, "cam01")[0]


def test_deactivated_entry_does_not_suppress(hnm_factory):
    hnm, _ = hnm_factory()
    c = crop(1)
    eid = hnm.add_false_alarm(c, BOX, "cam01", "steam", "alice", "bob")
    assert hnm.deactivate(eid)
    assert not hnm.is_known_false_alarm(c, BOX, "cam01")[0]


def test_missing_approver_rejected(hnm_factory):
    hnm, _ = hnm_factory()
    with pytest.raises(HNMRejected):
        hnm.add_false_alarm(crop(1), BOX, "cam01", "steam", "alice", None)
    with pytest.raises(HNMRejected):
        hnm.add_false_alarm(crop(1), BOX, "cam01", "steam", "alice", "  ")
    assert hnm.list_entries() == []


def test_cap_enforced(hnm_factory):
    hnm, _ = hnm_factory(max_entries_per_camera=3)
    for i in range(3):
        hnm.add_false_alarm(crop(i), BOX, "cam01", "r", "a", "b")
    with pytest.raises(HNMRejected):
        hnm.add_false_alarm(crop(9), BOX, "cam01", "r", "a", "b")
    hnm.add_false_alarm(crop(9), BOX, "cam02", "r", "a", "b")  # cap is per camera


def test_marking_relay_alarm_rejected(hnm_factory):
    hnm, _ = hnm_factory()
    for rule in RelayRule:
        with pytest.raises(HNMRejected):
            hnm.add_false_alarm(crop(1), BOX, "cam01", "r", "a", "b", relay_rule=rule)
    assert hnm.list_entries() == []


def test_persistence_roundtrip(hnm_factory, cfg, tmp_path):
    hnm, _ = hnm_factory()
    c = crop(1)
    eid = hnm.add_false_alarm(c, BOX, "cam01", "steam", "alice", "bob")
    hnm2 = HardNegativeMemory(cfg.hard_negative_memory, tmp_path / "hn", tmp_path / "logs", embed_fn=fake_embed,
                              clock=Clock())
    assert hnm2.is_known_false_alarm(c, BOX, "cam01")[1] == eid
