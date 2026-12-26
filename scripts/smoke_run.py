"""Headless end-to-end run: python scripts/smoke_run.py <video> [--detector yolo|rtdetr] [--no-vlm]"""
import argparse
import logging
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config_loader import load_config  # noqa: E402
from src.pipeline import Pipeline  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("video")
ap.add_argument("--detector", choices=["yolo", "rtdetr"])
ap.add_argument("--no-vlm", action="store_true")
ap.add_argument("--no-hnm", action="store_true")
ap.add_argument("--config", default=None, help="YAML config (default: $VISD_CONFIG or config.yaml)")
a = ap.parse_args()
logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

cfg = load_config(a.config, detector=a.detector)
cfg.logs.dir = "data/logs/smoke"
p = Pipeline(cfg, enable_vlm=not a.no_vlm, enable_hnm=not a.no_hnm)
max_conf = {}
def on_frame(pkt, recs):
    for tr in p.detector.tracks.values():
        max_conf[tr.label] = max(max_conf.get(tr.label, 0), tr.last_bbox.confidence)
t = time.time()
p.run(a.video, on_frame=on_frame)
run_s = time.time() - t
if p.vlm_worker:
    p.vlm_worker.wait_idle(300)
p.close()
pa = sorted(p.path_a_ms)
print(f"\n== {Path(a.video).name} | backend={cfg.path_a.detector} | frames={len(pa)} | wall {run_s:.1f}s")
print(f"Path A ms/frame: mean {sum(pa)/max(1,len(pa)):.1f}, p95 {pa[int(0.95*(len(pa)-1))] if pa else 0:.1f}, deadline misses {p.deadline_misses}")
print(f"max detector conf per label: { {k: round(v, 2) for k, v in max_conf.items()} }  relay latched: {p.relay.asserted}")
for r in p.alerts.sorted_records():
    v = r.vlm_verdict
    print(f"  {r.timestamp:5.1f}s {r.decision.value:32s} rule={r.relay_rule.value if r.relay_rule else '-':20s} "
          f"score={r.candidate.track_score:.2f} vlm={r.vlm_status.value}"
          + (f" [{v.hazard_type.value}, hazardous={v.is_hazardous}] {v.operator_summary}" if v else "")
          + (f" vlm_ms={r.vlm_latency_ms:.0f}" if r.vlm_latency_ms else "")
          + (" DISAGREES" if r.vlm_disagrees_with_relay else ""))
