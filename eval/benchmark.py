"""Offline event-level benchmark (spec §8).

    python eval/benchmark.py --manifest eval/manifest.csv [--calibrate] [--modes 1,2,3] [--no-vlm]

Each video is processed once; mode 1 (raw detector), mode 2 (Path A relay) and mode 3
(full system notifications) are all derived from that single run.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config_loader import AppConfig, load_config  # noqa: E402
from src.ingestion import stream_video  # noqa: E402
from src.path_a_detector import PathADetector  # noqa: E402
from src.pipeline import Pipeline  # noqa: E402
from src.relay_mock import HardwareRelayMock  # noqa: E402
from src.schemas import AlertDecision, BoundingBox  # noqa: E402

log = logging.getLogger("benchmark")

NOTIFYING = {AlertDecision.RELAY_ALARM, AlertDecision.PRE_ALARM_VLM_CONFIRMED, AlertDecision.PRE_ALARM_UNVERIFIED}
TP_SLACK_SEC = 2.0


@dataclass
class ManifestRow:
    video_path: str
    site_id: str
    split: str
    label: int
    event_start_sec: Optional[float]
    duration_sec: float


@dataclass
class VideoResult:
    row: ManifestRow
    raw_alarm_ts: List[float] = field(default_factory=list)  # mode 1
    relay_ts: List[float] = field(default_factory=list)  # mode 2 (== mode 3 relay by INV-1)
    pathA_notif_ts: List[float] = field(default_factory=list)  # mode 2 notifications (all Path A events)
    full_notif_ts: List[float] = field(default_factory=list)  # mode 3 notifications after HNM + VLM
    suppressed_ts: List[float] = field(default_factory=list)
    path_a_ms: List[float] = field(default_factory=list)
    vlm_ms: List[float] = field(default_factory=list)
    vlm_statuses: List[str] = field(default_factory=list)
    track_max_conf: Dict[int, float] = field(default_factory=dict)
    track_first_ts: Dict[int, float] = field(default_factory=dict)


def read_manifest(path: Path) -> List[ManifestRow]:
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            es = (r.get("event_start_sec") or "").strip()
            vp = Path(r["video_path"])
            if not (vp if vp.is_absolute() else ROOT / vp).exists():
                log.warning("Skipping %s: file not found (run scripts/download_assets.py)", vp)
                continue
            rows.append(ManifestRow(
                video_path=str(vp if vp.is_absolute() else ROOT / vp), site_id=r["site_id"].strip(),
                split=r["split"].strip(), label=int(r["label"]), event_start_sec=float(es) if es else None,
                duration_sec=float(r.get("duration_sec") or 0.0)))
    return rows


def video_duration(path: str) -> float:
    import cv2

    cap = cv2.VideoCapture(path)
    fps, n = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
    cap.release()
    return float(n / fps) if fps and fps > 0 else 0.0


def apply_calibration(conf: float, calib: Optional[dict]) -> float:
    if not calib:
        return conf
    c = min(max(conf, 1e-4), 1 - 1e-4)
    z = calib["a"] * math.log(c / (1 - c)) + calib["b"]
    return 1.0 / (1.0 + math.exp(-z))


def fit_platt(confs: List[float], labels: List[int], iters: int = 3000, lr: float = 0.1) -> dict:
    """Platt scaling on logit(conf): p = sigmoid(a * logit(c) + b)."""
    x = np.clip(np.asarray(confs, float), 1e-4, 1 - 1e-4)
    x = np.log(x / (1 - x))
    y = np.asarray(labels, float)
    a, b = 1.0, 0.0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(a * x + b)))
        a -= lr * float(np.mean((p - y) * x))
        b -= lr * float(np.mean(p - y))
    return {"a": a, "b": b, "n": int(len(y)), "positives": int(y.sum())}


class Runner:
    def __init__(self, cfg: AppConfig, enable_vlm: bool, weights: Optional[str] = None):
        self.cfg = cfg
        self.enable_vlm = enable_vlm
        self.base = PathADetector(cfg.path_a, cfg.camera_id, model_path=str(cfg.resolve(weights or cfg.path_a.model_path)))
        from src.hard_negative_memory import HardNegativeMemory

        self.eval_dir = cfg.resolve(cfg.logs.dir) / "eval"
        hn_dir = self.eval_dir / "hard_negatives"
        for p in (hn_dir / "metadata.json", hn_dir / "index.faiss", hn_dir / "vectors.npy"):
            if p.exists():
                p.unlink()  # fresh memory per benchmark: populated only from calibration
        self.hnm = HardNegativeMemory(cfg.hard_negative_memory, hn_dir, self.eval_dir)
        self.verifier = None
        if enable_vlm:
            from src.path_b_vlm import PathBVLMVerifier

            self.verifier = PathBVLMVerifier(cfg.path_b_vlm)
            log.info("Warming up VLM %s ...", cfg.path_b_vlm.model_name)
            if not self.verifier.warmup():
                log.warning("VLM warm-up failed; VLM calls may time out")
        self.calib: Optional[dict] = None

    def run_video(self, row: ManifestRow) -> VideoResult:
        res = VideoResult(row)
        cfg = self.cfg.model_copy(deep=True)
        cfg.camera_id = row.site_id
        cfg.logs.dir = str(self.eval_dir)
        r1 = cfg.path_a.relay_rules.r1_high_conf_score
        state = {"ts": 0.0}

        def detect(frame) -> List[BoundingBox]:
            dets = self.base.detect_raw(frame)
            if self.calib:
                dets = [d.model_copy(update={"confidence": apply_calibration(d.confidence, self.calib)}) for d in dets]
            if any(d.confidence >= r1 for d in dets):
                res.raw_alarm_ts.append(state["ts"])
            return dets

        det = PathADetector(cfg.path_a, row.site_id, detect_fn=detect)
        relay = HardwareRelayMock(self.eval_dir / "relay_events.jsonl")
        p = Pipeline(cfg, detector=det, hnm=self.hnm, verifier=self.verifier, relay=relay,
                     enable_vlm=self.enable_vlm, enable_hnm=True)

        def on_frame(pkt, recs):
            for tid, tr in det.tracks.items():
                res.track_first_ts.setdefault(tid, tr.created_ts)
                res.track_max_conf[tid] = max(res.track_max_conf.get(tid, 0.0), tr.last_bbox.confidence)

        def packets():
            for pkt in stream_video(row.video_path, cfg.ingestion.target_fps):
                state["ts"] = pkt.timestamp
                yield pkt

        try:
            p.run(None, on_frame=on_frame, packets=packets())
            if p.vlm_worker is not None:
                p.vlm_worker.wait_idle(timeout=max(60.0, 3 * cfg.path_b_vlm.timeout_sec * 4))
        finally:
            p.close()
        res.path_a_ms = list(p.path_a_ms)
        for r in p.alerts.sorted_records():
            if r.relay_fired:
                res.relay_ts.append(r.timestamp)
            res.pathA_notif_ts.append(r.timestamp)
            if r.decision in NOTIFYING:
                res.full_notif_ts.append(r.timestamp)
            else:
                res.suppressed_ts.append(r.timestamp)
            if r.vlm_latency_ms is not None:
                res.vlm_ms.append(r.vlm_latency_ms)
            res.vlm_statuses.append(r.vlm_status.value)
        if not row.duration_sec:
            row.duration_sec = video_duration(row.video_path)
        self._last_records = p.alerts.sorted_records()
        return res

    def scripted_operator_mark(self, row: ManifestRow) -> int:
        """Calibration negatives only: mark every non-relay pre-alarm as a nuisance."""
        import cv2

        from src.hard_negative_memory import HNMRejected

        n = 0
        for r in self._last_records:
            if r.relay_rule is not None or r.decision == AlertDecision.NOTIFICATION_SUPPRESSED_HNM:
                continue
            if not r.crop_image_path or not Path(r.crop_image_path).exists():
                continue
            crop = cv2.imread(r.crop_image_path)[..., ::-1].copy()
            try:
                self.hnm.add_false_alarm(crop, r.candidate.bbox, r.camera_id, f"calibration nuisance {Path(row.video_path).name}",
                                         author="scripted-operator", approver="scripted-approver")
                n += 1
            except HNMRejected as e:
                log.warning("HNM rejected: %s", e)
        return n


# --------------------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------------------

def _pct(xs: List[float], q: float) -> Optional[float]:
    return float(np.percentile(xs, q)) if xs else None


def _fmt(x, nd=2) -> str:
    return "-" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def event_metrics(results: List[VideoResult], attr: str) -> Dict:
    """Event-level TP/FN, time-to-detection, false alarms per camera-hour for one alarm stream."""
    tp = fn = fa = 0
    ttd: List[float] = []
    neg_hours = 0.0
    for r in results:
        ts = sorted(getattr(r, attr))
        if r.row.label == 1 and r.row.event_start_sec is not None:
            start = r.row.event_start_sec
            hits = [t for t in ts if t >= start - TP_SLACK_SEC]
            pre = [t for t in ts if t < start - TP_SLACK_SEC]
            fa += len(pre)
            neg_hours += max(0.0, start - TP_SLACK_SEC) / 3600.0
            if hits:
                tp += 1
                ttd.append(hits[0] - start)
            else:
                fn += 1
        else:
            fa += len(ts)
            neg_hours += r.row.duration_sec / 3600.0
    recall = tp / (tp + fn) if (tp + fn) else None
    precision = tp / (tp + fa) if (tp + fa) else None
    return {"tp": tp, "fn": fn, "false_alarms": fa, "neg_hours": neg_hours,
            "fa_per_cam_hour": (fa / neg_hours) if neg_hours > 0 else None,
            "recall": recall, "precision": precision,
            "ttd_median": _pct(ttd, 50), "ttd_p90": _pct(ttd, 90)}


def missed_due_to_advisory(results: List[VideoResult]) -> int:
    """Positive events Path A notified on time, but whose mode-3 notifications were all suppressed/deprioritized."""
    n = 0
    for r in results:
        if r.row.label != 1 or r.row.event_start_sec is None:
            continue
        lo = r.row.event_start_sec - TP_SLACK_SEC
        if any(t >= lo for t in r.pathA_notif_ts) and not any(t >= lo for t in r.full_notif_ts):
            n += 1
    return n


def summarize(test: List[VideoResult], modes: List[int]) -> str:
    lines = ["# VISD27 benchmark (test split only)", ""]
    pos = sum(1 for r in test if r.row.label == 1)
    neg_hours = sum(r.row.duration_sec for r in test if r.row.label == 0) / 3600.0
    if pos < 20 or neg_hours < 10:
        lines += [f"> WARNING: {pos} positive events and {neg_hours:.2f} negative camera-hours in the test split. "
                  "Below 20 positives / 10 camera-hours the numbers are anecdotal.", ""]
    streams = []
    if 1 in modes:
        streams.append(("Mode 1: raw detector (conf >= R1)", "raw_alarm_ts"))
    if 2 in modes:
        streams.append(("Mode 2: Path A relay alarms", "relay_ts"))
        streams.append(("Mode 2: Path A operator notifications (no HNM/VLM)", "pathA_notif_ts"))
    if 3 in modes:
        streams.append(("Mode 3: full system relay alarms (== mode 2 by INV-1)", "relay_ts"))
        streams.append(("Mode 3: full system operator notifications", "full_notif_ts"))
    lines += ["| Stream | TP | FN | Recall | Precision | FA | FA / cam-h | TTD median s | TTD P90 s |",
              "|---|---|---|---|---|---|---|---|---|"]
    table = {}
    for name, attr in streams:
        m = event_metrics(test, attr)
        table[name] = m
        lines.append(f"| {name} | {m['tp']} | {m['fn']} | {_fmt(m['recall'])} | {_fmt(m['precision'])} | "
                     f"{m['false_alarms']} | {_fmt(m['fa_per_cam_hour'])} | {_fmt(m['ttd_median'])} | {_fmt(m['ttd_p90'])} |")
    lines.append("")
    if 2 in modes and 3 in modes:
        a = event_metrics(test, "pathA_notif_ts")["false_alarms"]
        b = event_metrics(test, "full_notif_ts")["false_alarms"]
        red = (100.0 * (a - b) / a) if a else None
        lines.append(f"- Nuisance-notification reduction, mode 3 vs mode 2: **{_fmt(red, 1)} %** ({a} -> {b})")
        lines.append(f"- Missed-hazard rate due to Path B / HNM: **{missed_due_to_advisory(test)}** of {pos} positive events")
    pa = [x for r in test for x in r.path_a_ms]
    vl = [x for r in test for x in r.vlm_ms]
    sts = [s for r in test for s in r.vlm_statuses]
    to_rate = (sts.count("timeout") / len(sts)) if sts else None
    lines.append(f"- Path A latency per frame: mean {_fmt(float(np.mean(pa)) if pa else None, 1)} ms, "
                 f"P95 {_fmt(_pct(pa, 95), 1)} ms")
    lines.append(f"- VLM latency: mean {_fmt(float(np.mean(vl)) if vl else None, 0)} ms, P95 {_fmt(_pct(vl, 95), 0)} ms, "
                 f"timeout rate {_fmt(to_rate)}; statuses: { {s: sts.count(s) for s in sorted(set(sts))} }")
    return "\n".join(lines), table


def write_csv(path: Path, results: List[VideoResult]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["video_path", "site_id", "split", "label", "event_start_sec", "duration_sec",
                    "first_raw_alarm", "first_relay", "first_pathA_notif", "first_full_notif",
                    "n_relay", "n_pathA_notif", "n_full_notif", "n_suppressed", "vlm_statuses",
                    "path_a_ms_mean", "vlm_ms_mean"])
        for r in results:
            first = lambda xs: f"{min(xs):.2f}" if xs else ""  # noqa: E731
            w.writerow([r.row.video_path, r.row.site_id, r.row.split, r.row.label, r.row.event_start_sec,
                        f"{r.row.duration_sec:.1f}", first(r.raw_alarm_ts), first(r.relay_ts),
                        first(r.pathA_notif_ts), first(r.full_notif_ts), len(r.relay_ts), len(r.pathA_notif_ts),
                        len(r.full_notif_ts), len(r.suppressed_ts), "|".join(r.vlm_statuses),
                        f"{np.mean(r.path_a_ms):.1f}" if r.path_a_ms else "",
                        f"{np.mean(r.vlm_ms):.0f}" if r.vlm_ms else ""])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--weights", default=None)
    ap.add_argument("--calibrate", action="store_true", help="Fit Platt scaling on calibration split and apply it on test")
    ap.add_argument("--modes", default="1,2,3")
    ap.add_argument("--no-vlm", action="store_true")
    ap.add_argument("--tag", default="", help="Suffix for output files, e.g. cctv_det_yolo")
    ap.add_argument("--detector", choices=["yolo", "rtdetr"], default=None,
                    help="Path A backend (default: path_a.detector in config.yaml, i.e. yolo)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    cfg = load_config(args.config, detector=args.detector)
    log.info("Path A detector backend: %s (%s)", cfg.path_a.detector, cfg.path_a.model_path)
    modes = [int(m) for m in args.modes.split(",") if m.strip()]
    rows = read_manifest(Path(args.manifest))
    calib_rows = [r for r in rows if r.split == "calibration"]
    test_rows = [r for r in rows if r.split == "test"]
    overlap = {r.video_path for r in calib_rows} & {r.video_path for r in test_rows}
    if overlap:
        raise SystemExit(f"Videos appear in both calibration and test: {sorted(overlap)}")

    runner = Runner(cfg, enable_vlm=not args.no_vlm, weights=args.weights)

    # ---- Calibration split: HNM population (scripted operator) and optional calibration fit.
    confs, labels = [], []
    for row in calib_rows:
        t = time.time()
        res = runner.run_video(row)
        marked = runner.scripted_operator_mark(row) if row.label == 0 else 0
        log.info("[calibration] %s: %d Path A events, %d HNM entries added (%.1fs)",
                 Path(row.video_path).name, len(res.pathA_notif_ts), marked, time.time() - t)
        for tid, c in res.track_max_conf.items():
            if row.label == 0:
                confs.append(c); labels.append(0)
            elif row.event_start_sec is not None and res.track_first_ts.get(tid, 0) >= row.event_start_sec - TP_SLACK_SEC:
                confs.append(c); labels.append(1)
    if args.calibrate:
        if len(set(labels)) < 2:
            log.warning("Calibration needs both positive and negative tracks; skipping")
        else:
            runner.calib = fit_platt(confs, labels)
            (runner.eval_dir / "calibration.json").write_text(json.dumps(runner.calib, indent=2))
            log.info("Platt calibration: %s", runner.calib)

    # ---- Test split: HNM frozen (no marking).
    test_results = []
    for row in test_rows:
        t = time.time()
        res = runner.run_video(row)
        test_results.append(res)
        log.info("[test] %s: relay=%s notif(A)=%d notif(full)=%d suppressed=%d (%.1fs)", Path(row.video_path).name,
                 [round(x, 1) for x in res.relay_ts], len(res.pathA_notif_ts), len(res.full_notif_ts),
                 len(res.suppressed_ts), time.time() - t)

    md, table = summarize(test_results, modes)
    print(md)
    sfx = f"_{args.tag}" if args.tag else ""
    logs = cfg.resolve(cfg.logs.dir)
    out = logs / f"eval_results{sfx}.csv"
    write_csv(out, test_results)
    (logs / f"eval_summary{sfx}.md").write_text(md, encoding="utf-8")
    write_metrics_json(logs / f"eval_metrics{sfx}.json", args, cfg, test_results, table)
    print(f"\nWrote {out}")
    return 0


def write_metrics_json(path: Path, args, cfg: AppConfig, results: List[VideoResult], table: Dict) -> None:
    """Machine-readable results for the dashboard."""
    pa = [x for r in results for x in r.path_a_ms]
    vl = [x for r in results for x in r.vlm_ms]
    sts = [s for r in results for s in r.vlm_statuses]
    clips = []
    for r in results:
        first = lambda xs: round(min(xs), 2) if xs else None  # noqa: E731
        clips.append({
            "video": Path(r.row.video_path).name, "site_id": r.row.site_id, "label": r.row.label,
            "event_start_sec": r.row.event_start_sec, "duration_sec": round(r.row.duration_sec, 1),
            "first_raw_alarm": first(r.raw_alarm_ts), "first_relay": first(r.relay_ts),
            "first_pathA_notif": first(r.pathA_notif_ts), "first_full_notif": first(r.full_notif_ts),
            "relay_ts": [round(x, 2) for x in sorted(r.relay_ts)], "n_pathA_notif": len(r.pathA_notif_ts),
            "n_full_notif": len(r.full_notif_ts), "n_suppressed": len(r.suppressed_ts),
            "vlm_statuses": {s: r.vlm_statuses.count(s) for s in sorted(set(r.vlm_statuses))},
        })
    data = {
        "tag": args.tag, "manifest": Path(args.manifest).name, "detector": cfg.path_a.detector,
        "weights": cfg.path_a.model_path, "vlm": not args.no_vlm, "vlm_model": cfg.path_b_vlm.model_name,
        "calibrated": bool(args.calibrate), "finished_at": time.time(),
        "streams": table, "missed_due_to_advisory": missed_due_to_advisory(results),
        "path_a_ms": {"mean": float(np.mean(pa)) if pa else None, "p95": _pct(pa, 95)},
        "vlm_ms": {"mean": float(np.mean(vl)) if vl else None, "p95": _pct(vl, 95)},
        "vlm_statuses": {s: sts.count(s) for s in sorted(set(sts))},
        "clips": clips,
    }
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
