"""The dashboard "Try" tab: run one clip or a queue of clips, then verify chosen clips with the VLM.

Every clip run is self-contained: fresh tracker, fresh relay mock, own AlertStore. The relay is a
fact about the run (when it fired), so nothing carries over between runs and nothing needs a reset.
Path A decides the relay synchronously; the VLM is advisory and is either live (VLMWorker) or later
(the events' evidence is saved by EvidenceCollector and verified on request). INV-1..INV-5 hold:
VLM results only reach a run's AlertStore through make_vlm_callback.

Everything lives in a per-server-session temp folder; nothing about a run is persisted.
"""
from __future__ import annotations

import logging
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

import cv2
from PIL import Image

from src.config_loader import load_config
from src.ingestion import FramePacket, RingBuffer, stream_video
from src.path_a_detector import PathADetector
from src.path_b_vlm import build_evidence
from src.pipeline import AlertStore, Pipeline, make_vlm_callback
from src.relay_mock import HardwareRelayMock
from src.schemas import AlertDecision, AlertRecord, VLMStatus

log = logging.getLogger("try")
# events the operator can (re)send to the VLM
VERIFIABLE = {VLMStatus.PENDING, VLMStatus.TIMEOUT, VLMStatus.ERROR, VLMStatus.INVALID_OUTPUT}
LATER_TIMEOUT_SEC = 120.0  # verify-later has no alert deadline; a slow answer beats a timeout


def safe_name(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s).strip("._")[:100] or "clip"


class EvidenceCollector:
    """Stands in for VLMWorker during detection: persists each request for a later VLM pass."""

    def __init__(self, cfg: AppConfig, out_dir: Path, on_job: Callable[[AlertRecord, List[str], str], None]):
        self.cfg, self.out_dir, self.on_job = cfg, out_dir, on_job

    def submit(self, record: AlertRecord, frames) -> bool:
        images, composite = build_evidence(frames, record.candidate.bbox, record.event_id, self.cfg.path_b_vlm,
                                           self.out_dir)
        paths = []
        for i, im in enumerate(images):
            p = self.out_dir / f"{record.event_id}_{i}.jpg"
            im.save(p, quality=92)
            paths.append(str(p))
        record.evidence_image_path = composite
        self.on_job(record, paths, composite)
        return True

    def pending(self) -> int:
        return 0

    def wait_idle(self, timeout=None) -> bool:
        return True

    def stop(self) -> None:
        pass


@dataclass
class ClipRun:
    """One run of one clip. Records live in `store` and keep updating while the VLM answers."""
    video: str  # clip id, e.g. "cctv/sEmptyR2.avi"
    camera_id: str
    detector: str
    vlm_live: bool
    out_dir: Path
    status: str = "queued"  # queued | running | done | stopped | error
    store: Optional[AlertStore] = None
    relay: Optional[HardwareRelayMock] = None
    jobs: List[dict] = field(default_factory=list)  # saved VLM inputs: [{"event_id", "images"}]
    verify_status: Optional[str] = None  # None | queued | running | done
    video_ts: float = 0.0
    duration_sec: Optional[float] = None
    frames: int = 0
    path_a_ms: List[float] = field(default_factory=list)
    deadline_misses: int = 0
    error: Optional[str] = None
    started_at: Optional[float] = None
    finished_at: Optional[float] = None
    last_jpeg: Optional[bytes] = None  # last annotated frame (detector view of a finished run)
    frame_seq: int = 0

    def records(self):
        return self.store.sorted_records() if self.store else []

    def summary(self) -> dict:
        recs = self.records()
        relay_ts = sorted(r.timestamp for r in recs if r.relay_fired)
        job_ids = {j["event_id"] for j in self.jobs}
        to_verify = [r for r in recs if r.event_id in job_ids and r.vlm_status in VERIFIABLE]
        ok = [r for r in recs if r.vlm_status == VLMStatus.OK and r.vlm_verdict is not None]
        lat = [r.vlm_latency_ms for r in ok if r.vlm_latency_ms is not None]
        pa = sorted(self.path_a_ms)
        return {
            "video": self.video, "camera_id": self.camera_id, "detector": self.detector,
            "vlm_live": self.vlm_live, "status": self.status, "error": self.error,
            "video_ts": round(self.video_ts, 1), "duration_sec": self.duration_sec, "frames": self.frames,
            "relay_fired": bool(relay_ts), "relay_first_ts": round(relay_ts[0], 2) if relay_ts else None,
            "relay_ts": [round(t, 2) for t in relay_ts],
            "n_events": len(recs), "n_relay": len(relay_ts), "n_pre_alarms": len(recs) - len(relay_ts),
            "vlm": {
                "verified": len(ok),
                "hazardous": sum(1 for r in ok if r.vlm_verdict.is_hazardous),
                "disagrees_with_relay": sum(1 for r in recs if r.vlm_disagrees_with_relay),
                "pending_live": sum(1 for r in recs if self.vlm_live and r.vlm_status == VLMStatus.PENDING),
                "to_verify": len(to_verify),
                "ms_mean": round(sum(lat) / len(lat)) if lat else None,
                "verify_status": self.verify_status,
            },
            "path_a_ms_mean": round(sum(pa) / len(pa), 1) if pa else None,
            "path_a_ms_p95": round(pa[int(0.95 * (len(pa) - 1))], 1) if pa else None,
            "deadline_misses": self.deadline_misses, "frame_seq": self.frame_seq,
            "started_at": self.started_at, "finished_at": self.finished_at,
        }

    def to_json(self, record_json: Callable) -> dict:
        saved = {j["event_id"] for j in self.jobs}
        return {**self.summary(), "events": [{**record_json(r), "vlm_inputs": r.event_id in saved}
                                             for r in self.records()]}


class TryRunner:
    """One GPU job at a time: a detection queue (live view of the current clip) or a VLM verify pass."""

    def __init__(self, session_dir: Path, get_base: Callable[[str], PathADetector], hnm,
                 site_context: Callable[[], List[str]], gpu_busy: Callable[[], Optional[str]],
                 draw_overlay: Callable):
        self.session_dir = Path(session_dir)
        self.get_base, self.hnm, self.site_context = get_base, hnm, site_context
        self.gpu_busy, self.draw_overlay = gpu_busy, draw_overlay
        self.runs: Dict[str, ClipRun] = {}  # latest run per clip id (this server session only)
        self.queue: List[dict] = []  # clips waiting: {"video", "path", "camera", "duration"}
        self.queue_total = 0
        self.current: Optional[str] = None
        self.live: Optional[Pipeline] = None  # pipeline of the clip being run (for the overlay)
        self.frame_jpeg: Optional[bytes] = None
        self.frame_seq = 0
        self.realtime = False
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._seq = 0
        self._verifier = None  # live: timeout_sec from config (alerts must stay timely)
        self._later_verifier = None  # verify-later: no alert deadline, so a longer timeout
        self.verify_job = {"running": False, "done": 0, "total": 0, "current": None, "error": None,
                           "event_id": None}

    # ----------------------------- state -----------------------------
    def detecting(self) -> bool:
        return bool(self._thread and self._thread.is_alive())

    def busy(self) -> Optional[str]:
        if self.detecting():
            return "clips are being run; wait for the queue or stop it"
        if self.verify_job["running"]:
            return "the VLM is verifying clips; wait for it or stop it"
        return None

    def queued_ids(self) -> List[str]:
        return [c["video"] for c in self.queue]

    def status(self) -> dict:
        return {"detecting": self.detecting(), "current": self.current, "queue": self.queued_ids(),
                "queue_total": self.queue_total, "realtime": self.realtime, "frame_seq": self.frame_seq,
                "verify": dict(self.verify_job)}

    def stop(self) -> None:
        self._stop.set()

    # ----------------------------- detection queue -----------------------------
    def start(self, clips: List[dict], detector: str, vlm: bool, realtime: bool) -> None:
        """clips: [{"video", "path", "camera", "duration"}] run one after another."""
        if detector not in ("yolo", "rtdetr"):
            raise ValueError(f"unknown detector {detector}")
        if not clips:
            raise ValueError("pick at least one clip")
        with self._lock:
            busy = self.busy() or self.gpu_busy()
            if busy:
                raise RuntimeError(busy)
            self._stop.clear()
            self.queue, self.queue_total, self.realtime = list(clips), len(clips), realtime
            self._thread = threading.Thread(target=self._loop, args=(detector, vlm, realtime), daemon=True)
            self._thread.start()

    def _loop(self, detector: str, vlm: bool, realtime: bool) -> None:
        try:
            while self.queue and not self._stop.is_set():
                clip = self.queue.pop(0)
                self._run_clip(clip, detector, vlm, realtime)
        finally:
            self.queue, self.current = [], None

    def _live_worker(self, cfg, run: ClipRun):
        from src.vlm_worker import VLMWorker

        ev_dir = run.out_dir / "evidence"
        ev_dir.mkdir(parents=True, exist_ok=True)
        c = cfg.path_b_vlm
        # warm-up uses a long-timeout client, so a cold model load is not aborted; it is quick when loaded
        return VLMWorker(self._get_verifier(), lambda frames, bbox, eid: build_evidence(frames, bbox, eid, c, ev_dir),
                         self.site_context, make_vlm_callback(run.store), max_queue=c.max_queue, warmup=True)

    def _get_verifier(self):
        if self._verifier is None:
            from src.path_b_vlm import PathBVLMVerifier

            self._verifier = PathBVLMVerifier(load_config().path_b_vlm)
        return self._verifier

    def _run_clip(self, clip: dict, detector: str, vlm: bool, realtime: bool) -> None:
        self._seq += 1
        out = self.session_dir / "runs" / f"{self._seq:03d}_{safe_name(clip['video'])}"
        out.mkdir(parents=True, exist_ok=True)
        cfg = load_config(detector=detector)
        cfg.camera_id = clip["camera"]
        cfg.logs.dir = str(out)
        run = ClipRun(video=clip["video"], camera_id=clip["camera"], detector=detector, vlm_live=vlm, out_dir=out,
                      status="running", duration_sec=clip.get("duration"), started_at=time.time())
        run.store = AlertStore(out / "alerts.jsonl")
        run.relay = HardwareRelayMock(out / "relay_events.jsonl")  # fresh relay per run
        # Save every event's VLM input (the same 3 frames the live worker would get), so any event,
        # including cooldown-skipped pre-alarms, can be sent to the VLM later from the dashboard.
        (out / "vlm_inputs").mkdir(exist_ok=True)
        saver = EvidenceCollector(cfg, out / "vlm_inputs",
                                  lambda rec, paths, comp: run.jobs.append({"event_id": rec.event_id, "images": paths}))
        worker = self._live_worker(cfg, run) if vlm else saver
        det = PathADetector(cfg.path_a, clip["camera"], detect_fn=self.get_base(detector).detect_raw)
        p = Pipeline(cfg, detector=det, hnm=self.hnm, relay=run.relay, vlm_worker=worker, alerts=run.store)
        self.runs[run.video], self.current, self.live = run, run.video, p
        try:
            ring = RingBuffer(cfg.ingestion.ring_maxlen)
            prev: Optional[FramePacket] = None
            wall0, vid0 = time.perf_counter(), None
            for pkt in stream_video(clip["path"], cfg.ingestion.target_fps):
                if self._stop.is_set():
                    break
                if realtime:
                    vid0 = pkt.timestamp if vid0 is None else vid0
                    lag = (pkt.timestamp - vid0) - (time.perf_counter() - wall0)
                    if lag > 0:
                        time.sleep(lag)
                recs = p.process_packet(pkt, prev, ring)
                if recs:
                    saved = {j["event_id"] for j in run.jobs}
                    for rec in recs:
                        if rec.event_id not in saved:
                            saver.submit(rec, ring.get_at_offsets([-2, -1, 0]))
                prev = pkt
                run.video_ts, run.frames = pkt.timestamp, run.frames + 1
                run.path_a_ms, run.deadline_misses = p.path_a_ms, p.deadline_misses
                self._publish(pkt, p, run)
            if vlm:  # let live verdicts arrive before the GPU moves on; Stop skips the wait
                while worker.pending() and not self._stop.is_set():
                    time.sleep(0.3)
            run.status = "stopped" if self._stop.is_set() else "done"
        except Exception as e:  # surface to the UI
            log.exception("run failed for %s", run.video)
            run.status, run.error = "error", repr(e)
        finally:
            if vlm:
                worker.stop()
            run.finished_at = time.time()

    def _publish(self, pkt: FramePacket, p: Pipeline, run: ClipRun) -> None:
        img = self.draw_overlay(pkt.frame_bgr, p, pkt.timestamp)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            self.frame_jpeg = run.last_jpeg = buf.tobytes()
            self.frame_seq += 1
            run.frame_seq += 1

    def _get_later_verifier(self):
        if self._later_verifier is None:
            from src.path_b_vlm import PathBVLMVerifier

            c = load_config().path_b_vlm
            c.timeout_sec = max(c.timeout_sec, LATER_TIMEOUT_SEC)
            self._later_verifier = PathBVLMVerifier(c)
        return self._later_verifier

    # ----------------------------- VLM later, on chosen clips -----------------------------
    def start_verify(self, videos: List[str], event_ids: Optional[List[str]] = None) -> int:
        """Verify the unverified events of whole clips, or exactly `event_ids` of one clip (any status)."""
        with self._lock:
            busy = self.busy() or self.gpu_busy()
            if busy:
                raise RuntimeError(busy)
            if event_ids:
                run = self.runs.get(videos[0]) if len(videos) == 1 else None
                saved = {j["event_id"] for j in run.jobs} if run else set()
                only = [e for e in event_ids if e in saved]
                if not only:
                    raise ValueError("no saved VLM input for this event; run the clip again")
                run.verify_status = "queued"
                self._stop.clear()
                self.verify_job.update(running=True, done=0, total=len(only), current="warming up the VLM",
                                       error=None)
                threading.Thread(target=self._verify, args=([run], set(only)), daemon=True).start()
                return len(only)
            runs = [self.runs[v] for v in videos if v in self.runs and self.runs[v].summary()["vlm"]["to_verify"]]
            if not runs:
                raise ValueError("nothing to verify: run detection first, or these clips are already verified")
            total = sum(r.summary()["vlm"]["to_verify"] for r in runs)
            for r in runs:
                r.verify_status = "queued"
            self._stop.clear()
            self.verify_job.update(running=True, done=0, total=total, current="warming up the VLM", error=None)
            threading.Thread(target=self._verify, args=(runs,), daemon=True).start()
            return total

    def _verify(self, runs: List[ClipRun], only: Optional[set] = None) -> None:
        done = 0
        try:
            verifier = self._get_later_verifier()
            verifier.warmup()  # long-timeout client: a cold load is not aborted
            for run in runs:
                if self._stop.is_set():
                    break
                run.verify_status = "running"
                apply = make_vlm_callback(run.store)  # advisory fields only; relay_fired untouched
                verdict_tracks = set()  # one verdict per pre-alarm track, every relay alarm
                for job in run.jobs:
                    if self._stop.is_set():
                        break
                    rec = run.store.get(job["event_id"])
                    if rec is None or (only is not None and rec.event_id not in only):
                        continue
                    if only is None and rec.vlm_status not in VERIFIABLE:
                        continue
                    self.verify_job["current"] = f"{run.video} · t={rec.timestamp:.1f}s"
                    self.verify_job["event_id"] = rec.event_id
                    if only is None and rec.decision != AlertDecision.RELAY_ALARM and rec.track_id in verdict_tracks:
                        apply(rec, VLMStatus.DROPPED_STALE, None, None, None)
                    else:
                        images = [Image.open(p).convert("RGB") for p in job["images"]]
                        status, verdict, ms = verifier.verify(images, rec.candidate, self.site_context())
                        apply(rec, status, verdict, ms, None)
                        if status == VLMStatus.OK:
                            verdict_tracks.add(rec.track_id)
                    done += 1
                    self.verify_job["done"] = done
                run.verify_status = None if self._stop.is_set() else "done"
        except Exception as e:
            log.exception("VLM verify failed")
            self.verify_job["error"] = repr(e)
        finally:
            for run in runs:
                if run.verify_status in ("queued", "running"):
                    run.verify_status = None
            self.verify_job.update(running=False, current=None, event_id=None)
