"""Milestone 5 hard-negative check (spec §9).

    python scripts/hnm_check.py <nuisance_video> <real_smoke_video> [--detector rtdetr] [--split-sec S]

1. Calibration: run the first part of <nuisance_video> (t < split) on camera "hnm-cam"; a scripted
   operator marks every resulting pre-alarm as a nuisance (with approver).
2. Test A: run the *different*, later part (t >= split) of the same camera -> expect suppression.
3. Test B: same later part, but the nuisance region is replaced with real smoke from
   <real_smoke_video> (synthetic composite, same position) -> expect NO suppression.
VLM is disabled: this isolates HNM behaviour.
"""
import argparse
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config_loader import load_config  # noqa: E402
from src.hard_negative_memory import HardNegativeMemory  # noqa: E402
from src.ingestion import FramePacket, stream_video  # noqa: E402
from src.path_a_detector import PathADetector  # noqa: E402
from src.pipeline import Pipeline  # noqa: E402
from src.relay_mock import HardwareRelayMock  # noqa: E402
from src.schemas import AlertDecision  # noqa: E402

CAM = "hnm-cam"

ap = argparse.ArgumentParser()
ap.add_argument("nuisance_video")
ap.add_argument("real_smoke_video")
ap.add_argument("--detector", choices=["yolo", "rtdetr"])
ap.add_argument("--split-sec", type=float, default=None)
a = ap.parse_args()

cfg = load_config(detector=a.detector)
cfg.camera_id = CAM
out = ROOT / "data/logs/hnm_check"
shutil.rmtree(out, ignore_errors=True)
cfg.logs.dir = str(out)

base = PathADetector(cfg.path_a, CAM, model_path=str(cfg.resolve(cfg.path_a.model_path)))
hnm = HardNegativeMemory(cfg.hard_negative_memory, out / "hard_negatives", out)
packets = list(stream_video(a.nuisance_video, cfg.ingestion.target_fps))
split = a.split_sec if a.split_sec is not None else packets[-1].timestamp / 2
smoke_frames = [p.frame_bgr for p in stream_video(a.real_smoke_video, cfg.ingestion.target_fps)]


def run(pkts, tag):
    det = PathADetector(cfg.path_a, CAM, detect_fn=base.detect_raw)
    p = Pipeline(cfg, detector=det, hnm=hnm, relay=HardwareRelayMock(out / f"relay_{tag}.jsonl"), enable_vlm=False)
    p.run(None, packets=pkts)
    return p.alerts.sorted_records()


def show(tag, recs):
    print(f"\n[{tag}] {len(recs)} records")
    for r in recs:
        print(f"  t={r.timestamp:5.1f}s {r.decision.value:30s} relay={r.relay_fired} bbox={r.candidate.bbox.as_xyxy()}"
              f" label={r.candidate.bbox.label} hnm={r.hnm_matched_id} sim={r.hnm_similarity}")


# 1) Calibration half + scripted operator
calib = run([p for p in packets if p.timestamp < split], "calib")
show("calibration (t < %.1fs)" % split, calib)
marked = []
for r in calib:
    if r.relay_rule is None and r.decision != AlertDecision.NOTIFICATION_SUPPRESSED_HNM:
        crop = cv2.imread(r.crop_image_path)[..., ::-1].copy()
        marked.append(hnm.add_false_alarm(crop, r.candidate.bbox, CAM, "scripted nuisance", "scripted-operator",
                                          "scripted-approver"))
print(f"marked {len(marked)} hard negatives: {marked}")
if not marked:
    sys.exit("No pre-alarms in the calibration part: nothing to mark (try another clip/detector).")
regions = [tuple(e["bbox"]) for e in hnm.list_entries()]

# 2) Different later clip, same camera
test_a = run([p for p in packets if p.timestamp >= split], "testA")
show("test A: later clip, same camera (expect SUPPRESSED)", test_a)


# 3) Same later clip with real smoke pasted into the marked region(s)
def composite(p: FramePacket, i: int) -> FramePacket:
    f = p.frame_bgr.copy()
    src = smoke_frames[i % len(smoke_frames)]
    for (x1, y1, x2, y2) in regions:
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(f.shape[1], x2), min(f.shape[0], y2)
        if x2 - x1 > 4 and y2 - y1 > 4:
            f[y1:y2, x1:x2] = cv2.resize(src, (x2 - x1, y2 - y1), interpolation=cv2.INTER_AREA)
    return FramePacket(p.frame_index, p.timestamp, f)


later = [p for p in packets if p.timestamp >= split]
test_b = run([composite(p, i) for i, p in enumerate(later)], "testB")
show("test B: real smoke at the same position (expect NOT suppressed)", test_b)
cv2.imwrite(str(out / "testB_example.jpg"), composite(later[len(later) // 2], len(later) // 2).frame_bgr)


def frac(recs):
    adv = [r for r in recs if r.relay_rule is None]
    s = sum(r.decision == AlertDecision.NOTIFICATION_SUPPRESSED_HNM for r in adv)
    return s, len(adv)


sa, na = frac(test_a)
sb, nb = frac(test_b)
print(f"\nRESULT test A (nuisance, different clip): {sa}/{na} pre-alarms suppressed")
print(f"RESULT test B (real smoke, same position): {sb}/{nb} pre-alarms suppressed; "
      f"relay alarms: {sum(r.relay_fired for r in test_b)} (HNM can never suppress these)")
