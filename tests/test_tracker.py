from src.path_a_detector import PathADetector, merge_same_label
from src.schemas import RelayRule
from tests.conftest import const_flow, make_box, make_packet

FPS = 3.0


def feed(det, conf_seq, box=(100, 100, 200, 200), label="smoke"):
    events, prev = [], None
    for i, c in enumerate(conf_seq):
        pkt = make_packet(i, FPS)
        dets = [] if c is None else [make_box(*box, conf=c, label=label)]
        events += det.process_detections(dets, pkt, prev)
        prev = pkt
    return events


def moving_detector(cfg):
    # Lateral motion above min_flow_norm keeps the physics gate open for a static-sized box.
    return PathADetector(cfg.path_a, "cam01", detect_fn=lambda f: [], flow_fn=const_flow(0.03, 0.0))


def test_r2_fires_only_after_sustain(cfg):
    det = moving_detector(cfg)
    sustain = cfg.path_a.relay_rules.r2_sustain_sec
    events = feed(det, [0.5] * int(40 * FPS))
    relay = [e for e in events if e.relay_rule is not None]
    assert len(relay) == 1 and relay[0].relay_rule == RelayRule.R2_SUSTAINED
    # Gate first passes once min_persistence_frames are in the window.
    first_qualified_ts = (cfg.path_a.min_persistence_frames - 1) / FPS
    assert relay[0].timestamp - first_qualified_ts >= sustain - 1e-6
    assert relay[0].timestamp - first_qualified_ts < sustain + 1.0 / FPS + 1e-6
    assert relay[0].sustained_sec >= sustain


def test_r2_resets_on_gap(cfg):
    det = moving_detector(cfg)
    sustain = cfg.path_a.relay_rules.r2_sustain_sec
    pre_gap = int(15 * FPS)  # 15 s qualified: not enough on its own
    gap = int(5 * FPS)  # confidence drops to 0.3 -> score < r2_low_conf_score once window clears
    post = int(30 * FPS)
    seq = [0.5] * pre_gap + [0.3] * gap + [0.5] * post
    events = feed(det, seq)
    relay = [e for e in events if e.relay_rule is not None]
    assert len(relay) == 1
    requal_ts = (pre_gap + gap) / FPS
    # Without the reset it would fire around 15 + ~5 = 20 s; with the reset it must be >= requal + 20 s.
    assert relay[0].timestamp >= requal_ts + sustain - 1e-6
    assert len(det.tracks) == 1  # same track throughout


def test_r1_high_confidence(cfg):
    det = moving_detector(cfg)
    events = feed(det, [0.95] * 15)
    relay = [e for e in events if e.relay_rule is not None]
    assert len(relay) == 1 and relay[0].relay_rule == RelayRule.R1_HIGH_CONFIDENCE
    # Fires exactly when persistence is reached.
    assert relay[0].frame_index == cfg.path_a.min_persistence_frames - 1


def test_no_relay_without_gate(cfg):
    det = PathADetector(cfg.path_a, "cam01", detect_fn=lambda f: [], flow_fn=const_flow(0.0, 0.0))
    assert feed(det, [0.95] * 90) == []


def test_track_emits_at_most_one_pre_and_one_relay(cfg):
    det = moving_detector(cfg)
    # Score rises from pre-alarm level to sustained R2 level, then to R1 level.
    seq = [0.3] * 30 + [0.5] * 90 + [0.95] * 30
    events = feed(det, seq)
    pre = [e for e in events if e.relay_rule is None]
    relay = [e for e in events if e.relay_rule is not None]
    assert len(pre) == 1 and len(relay) == 1
    assert pre[0].track_id == relay[0].track_id
    assert pre[0].timestamp < relay[0].timestamp
    assert pre[0].event_id != relay[0].event_id


def test_r1_direct_suppresses_pre_alarm(cfg):
    det = moving_detector(cfg)
    events = feed(det, [0.95] * 40)
    assert len(events) == 1 and events[0].relay_rule == RelayRule.R1_HIGH_CONFIDENCE


def test_track_expiry_and_new_track(cfg):
    det = moving_detector(cfg)
    seq = [0.5] * 6 + [None] * 9 + [0.5] * 6  # 3 s gap > track_expiry_sec
    feed(det, seq)
    assert list(det.tracks.keys()) == [2]


def test_association_by_label_and_merge(cfg):
    det = moving_detector(cfg)
    pkt = make_packet(0)
    det.process_detections(
        [make_box(100, 100, 200, 200, label="smoke"), make_box(100, 100, 200, 200, label="flame"),
         make_box(400, 300, 500, 400, label="smoke")], pkt, None)
    assert len(det.tracks) == 3
    merged = merge_same_label([make_box(100, 100, 200, 200, 0.6), make_box(110, 110, 205, 205, 0.7)])
    assert len(merged) == 1 and merged[0].confidence == 0.7 and merged[0].x2 == 205
