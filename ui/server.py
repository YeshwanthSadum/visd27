"""VISD27 operator API (FastAPI). Serves the npm-built dashboard from dashboard/dist.

    python ui/server.py [--detector yolo|rtdetr] [--no-vlm] [--no-hnm] [--port 8000]
"""
from __future__ import annotations

import argparse
import atexit
import csv
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fastapi import FastAPI, File, Form, HTTPException, UploadFile  # noqa: E402
from fastapi.responses import FileResponse, Response  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from pydantic import BaseModel  # noqa: E402

from src.config_loader import load_config  # noqa: E402
from src.pipeline import Pipeline  # noqa: E402
from src.schemas import AlertDecision  # noqa: E402
from ui import media  # noqa: E402

log = logging.getLogger("server")
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv"}


# --------------------------------------------------------------------------------------
# Runtime state
# --------------------------------------------------------------------------------------

class Runtime:
    VIDEO_ROOTS = {"cctv": "data/cctv/visifire", "web": "data/sample_videos"}
    MANIFESTS = ("eval/manifest_cctv.csv", "eval/manifest.csv")

    def __init__(self, enable_vlm: bool, enable_hnm: bool, detector: Optional[str] = None):
        self.cfg = load_config(detector=detector)
        self.default_detector = self.cfg.path_a.detector
        self._bases: dict = {}  # backend -> PathADetector holding the loaded model
        base = self._base(self.default_detector)
        # Holds the shared HNM and site context; each Try run builds its own Pipeline around them.
        self.pipeline = Pipeline(self.cfg, detector=base, enable_vlm=False, enable_hnm=enable_hnm)
        self.enable_vlm, self.enable_hnm = enable_vlm, enable_hnm
        self.gt = self._load_ground_truth()
        # Uploads, previews and run outputs live only for this server session.
        for old in Path(tempfile.gettempdir()).glob("visd_try_*"):  # left behind by a killed server
            shutil.rmtree(old, ignore_errors=True)
        self.session_dir = Path(tempfile.mkdtemp(prefix="visd_try_"))
        self.upload_dir = self.session_dir / "uploads"
        self.upload_dir.mkdir()
        self.media_dir = self.session_dir / "media"
        self.upload_cameras: dict = {}  # upload file name -> camera id (sub-folder name)
        atexit.register(shutil.rmtree, self.session_dir, True)
        self._lock = threading.Lock()
        self.bench_proc: Optional[subprocess.Popen] = None
        self.bench = {"running": False, "tag": None, "detector": None, "vlm": None, "done": 0, "total": 0,
                      "lines": [], "returncode": None, "started_at": None}
        from ui.try_runs import TryRunner

        self.runner = TryRunner(self.session_dir, self._base, self.pipeline.hnm,
                                lambda: list(self.pipeline.site_context), lambda: self.gpu_busy(exclude="try"),
                                draw_overlay)

    def gpu_busy(self, exclude: str = "") -> Optional[str]:
        """One GPU job at a time: Try runs/verification or a benchmark (else they stall each other)."""
        if exclude != "try":
            busy = self.runner.busy()
            if busy:
                return busy
        if exclude != "bench" and self.bench["running"]:
            return "a benchmark is running; wait for it or stop it"
        return None

    # ----------------------------- models -----------------------------
    def _base(self, backend: str):
        from src.path_a_detector import PathADetector

        if backend not in self._bases:
            c = load_config(detector=backend)
            self._bases[backend] = PathADetector(c.path_a, "base", model_path=str(c.resolve(c.path_a.model_path)))
        return self._bases[backend]

    # ----------------------------- videos -----------------------------
    def _load_ground_truth(self) -> dict:
        gt = {}
        for m in self.MANIFESTS:
            path = self.cfg.resolve(m)
            if not path.exists():
                continue
            with open(path, newline="", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    es = (r.get("event_start_sec") or "").strip()
                    gt.setdefault(Path(r["video_path"]).name, {
                        "label": int(r["label"]), "event_start_sec": float(es) if es else None,
                        "site_id": r["site_id"], "split": r["split"], "manifest": Path(m).name})
        return gt

    def roots(self) -> dict:
        return {"cctv": self.cfg.resolve("data/cctv/visifire"), "web": self.cfg.resolve("data/sample_videos"),
                "upload": self.upload_dir}

    def camera_for(self, group: str, name: str, gt: Optional[dict]) -> str:
        if group == "upload":
            return self.upload_cameras.get(name, "upload")
        return (gt or {}).get("site_id") or self.cfg.camera_id  # same camera id across clips of one site (HNM)

    def clip_info(self, group: str, p: Path) -> dict:
        vid = f"{group}/{p.name}"
        gt = self.gt.get(p.name) if group != "upload" else None
        try:
            meta = media.probe(p)
        except Exception:
            meta = {}
        run = self.runner.runs.get(vid)
        return {"id": vid, "name": p.name, "group": group, "gt": gt, "camera_id": self.camera_for(group, p.name, gt),
                "duration_sec": meta.get("duration_sec"), "width": meta.get("width"), "height": meta.get("height"),
                "temporary": group == "upload", "queued": vid in self.runner.queued_ids(),
                "run": run.summary() if run else None}

    def list_clips(self) -> List[dict]:
        out = []
        for group, d in self.roots().items():
            if d.exists():
                out += [self.clip_info(group, p) for p in sorted(d.iterdir()) if p.suffix.lower() in VIDEO_EXT]
        return out

    def resolve_clip(self, video_id: str):
        group, _, name = video_id.partition("/")
        roots = self.roots()
        if group not in roots or not name:
            raise HTTPException(404, f"unknown clip: {video_id}")
        path = (roots[group] / Path(name).name).resolve()
        if not path.exists():
            raise HTTPException(404, f"clip not found: {video_id}")
        return group, path

    def add_uploads(self, items: List[tuple]) -> List[str]:
        """items: [(relative_path, fileobj)]. Camera id = the file's parent folder name."""
        from ui.try_runs import safe_name

        ids = []
        for rel, fobj in items:
            relp = Path(str(rel).replace("\\", "/"))
            if relp.suffix.lower() not in VIDEO_EXT:
                continue
            camera = safe_name(relp.parts[-2]) if len(relp.parts) >= 2 else "upload"
            name = safe_name(relp.stem) + relp.suffix.lower()
            if (self.upload_dir / name).exists() and self.upload_cameras.get(name) != camera:
                name = f"{camera}_{name}"  # same file name in two folders
            with open(self.upload_dir / name, "wb") as out:
                shutil.copyfileobj(fobj, out, 1 << 20)
            self.upload_cameras[name] = camera
            ids.append(f"upload/{name}")
        if not ids:
            raise HTTPException(400, "no video files (.mp4 .avi .mov .mkv) in the upload")
        return ids

    def start_try(self, videos: List[str], detector: Optional[str], vlm: bool, realtime: bool) -> None:
        if vlm and not self.enable_vlm:
            raise HTTPException(400, "the VLM is disabled on this server (--no-vlm)")
        clips = []
        for v in dict.fromkeys(videos):
            group, path = self.resolve_clip(v)
            gt = self.gt.get(path.name) if group != "upload" else None
            clips.append({"video": v, "path": str(path), "camera": self.camera_for(group, path.name, gt),
                          "duration": media.probe(path).get("duration_sec")})
        try:
            self.runner.start(clips, detector or self.default_detector, vlm, realtime)
        except ValueError as e:
            raise HTTPException(400, str(e))
        except RuntimeError as e:
            raise HTTPException(409, str(e))

    # ----------------------------- benchmark jobs -----------------------------
    def start_benchmark(self, detector: str, vlm: bool, manifest: str = "eval/manifest_cctv.csv") -> str:
        if detector not in ("yolo", "rtdetr"):
            raise HTTPException(400, f"unknown detector {detector}")
        with self._lock:
            busy = self.gpu_busy()
            if busy:
                raise HTTPException(409, busy)
            tag = f"cctv_{'full' if vlm else 'det'}_{detector}"
            mpath = self.cfg.resolve(manifest)
            with open(mpath, newline="", encoding="utf-8") as f:
                total = sum(1 for _ in csv.DictReader(f))
            cmd = [sys.executable, str(ROOT / "eval" / "benchmark.py"), "--manifest", str(mpath),
                   "--detector", detector, "--tag", tag] + ([] if vlm else ["--no-vlm"])
            logf = self.cfg.resolve(self.cfg.logs.dir) / f"bench_ui_{tag}.log"
            self.bench.update(running=True, tag=tag, detector=detector, vlm=vlm, done=0, total=total, lines=[],
                              returncode=None, started_at=time.time(), log=str(logf))
            self.bench_proc = subprocess.Popen(cmd, cwd=str(ROOT), stdout=open(logf, "w", encoding="utf-8"),
                                               stderr=subprocess.STDOUT)
            threading.Thread(target=self._watch_bench, args=(self.bench_proc, logf), daemon=True).start()
            return tag

    def _watch_bench(self, proc: subprocess.Popen, logf: Path) -> None:
        while True:
            rc = proc.poll()
            try:
                lines = [l.split("INFO benchmark: ", 1)[1].strip() for l in logf.read_text(encoding="utf-8",
                         errors="replace").splitlines() if "INFO benchmark: [" in l]
                self.bench.update(lines=lines[-30:], done=len(lines))
            except OSError:
                pass
            if rc is not None:
                self.bench.update(running=False, returncode=rc)
                return
            time.sleep(1.0)

    def stop_benchmark(self) -> None:
        if self.bench_proc and self.bench_proc.poll() is None:
            self.bench_proc.terminate()

    def benchmark_results(self) -> List[dict]:
        out = []
        for f in sorted(self.cfg.resolve(self.cfg.logs.dir).glob("eval_metrics_cctv_*.json")):
            try:
                out.append(json.loads(f.read_text(encoding="utf-8")))
            except (OSError, ValueError):
                continue
        return out


def draw_overlay(frame: np.ndarray, pipeline: Pipeline, ts: float) -> np.ndarray:
    """Detector view: tracked boxes only (time, relay and speed are shown by the dashboard).
    Small CCTV frames are upscaled first so labels stay readable."""
    h, w = frame.shape[:2]
    f = 960 / max(h, w) if max(h, w) > 960 else (640 / w if w < 640 else 1.0)
    img = cv2.resize(frame, (int(w * f), int(h * f))) if f != 1.0 else frame.copy()
    for tr in pipeline.detector.tracks.values():
        b = tr.last_bbox
        x1, y1, x2, y2 = (int(v * f) for v in (b.x1, b.y1, b.x2, b.y2))
        # BGR: red = relay, amber = pre-alarm, indigo = tracked
        color = (38, 38, 220) if tr.relay_rule_emitted else ((11, 158, 245) if tr.pre_alarm_emitted else (229, 70, 79))
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        label = f"#{tr.track_id} {b.label} {b.confidence:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        ty = max(th + 6, y1)
        cv2.rectangle(img, (x1, ty - th - 6), (x1 + tw + 6, ty), color, -1)
        cv2.putText(img, label, (x1 + 3, ty - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 0, 0) if tr.pre_alarm_emitted and not tr.relay_rule_emitted else (255, 255, 255), 1, cv2.LINE_AA)
    return img


# --------------------------------------------------------------------------------------
# API
# --------------------------------------------------------------------------------------

class TryRunReq(BaseModel):
    videos: List[str]
    detector: Optional[str] = None  # "yolo" | "rtdetr"; default from config
    vlm: bool = False  # verify events live (advisory)
    realtime: bool = True


class VerifyReq(BaseModel):
    videos: List[str]
    event_ids: Optional[List[str]] = None  # verify exactly these events of the one clip in `videos`


class BenchReq(BaseModel):
    detector: str = "yolo"
    vlm: bool = False


class SiteContextReq(BaseModel):
    lines: List[str]
    author: str


class FeedbackReq(BaseModel):
    video: str
    event_id: str
    reason: str
    author: str
    approver: Optional[str] = None


def record_json(r) -> dict:
    d = r.model_dump(mode="json")
    d["has_evidence"] = bool(r.evidence_image_path or r.crop_image_path)
    d["markable"] = r.relay_rule is None and not r.relay_fired and r.decision != AlertDecision.NOTIFICATION_SUPPRESSED_HNM
    return d


def create_app(rt: Runtime) -> FastAPI:
    app = FastAPI(title="VISD27")
    p = rt.pipeline  # shared HNM + site context

    @app.get("/api/status")
    def status():
        return {
            "detector": {"default": rt.default_detector, "loaded": sorted(rt._bases)},
            "try": rt.runner.status(),
            "site_context": {"lines": p.site_context, "version": p.site_context_version,
                             "author": p.site_context_author},
            "vlm": {"enabled": rt.enable_vlm, "model": rt.cfg.path_b_vlm.model_name},
            "benchmark": {k: v for k, v in rt.bench.items() if k != "lines"},
            "gpu_busy": rt.gpu_busy(),
            "hnm_enabled": rt.enable_hnm,
        }

    # ----------------------------- clips -----------------------------
    @app.get("/api/clips")
    def clips():
        return rt.list_clips()

    @app.post("/api/uploads")
    async def upload(files: List[UploadFile] = File(...), paths: List[str] = Form(default=[])):
        rels = [paths[i] if i < len(paths) and paths[i] else (f.filename or f"clip{i}.mp4")
                for i, f in enumerate(files)]
        return {"ids": rt.add_uploads([(r, f.file) for r, f in zip(rels, files)])}

    @app.delete("/api/uploads")
    def delete_upload(video: str):
        group, path = rt.resolve_clip(video)
        if group != "upload":
            raise HTTPException(400, "only uploaded clips can be removed")
        if video == rt.runner.current or video in rt.runner.queued_ids():
            raise HTTPException(409, "this clip is being run")
        path.unlink(missing_ok=True)
        rt.runner.runs.pop(video, None)
        return {"ok": True}

    @app.get("/api/thumb")
    def thumb(video: str):
        _, path = rt.resolve_clip(video)
        try:
            out = media.thumbnail(path, rt.media_dir)
        except ValueError as e:
            raise HTTPException(415, str(e))
        return FileResponse(str(out), media_type="image/jpeg", headers={"Cache-Control": "max-age=3600"})

    @app.get("/api/preview")
    def preview(video: str):
        """The original clip as browser-playable H.264 MP4 (transcoded once, then cached)."""
        _, path = rt.resolve_clip(video)
        try:
            out = media.preview_mp4(path, rt.media_dir)
        except (RuntimeError, subprocess.TimeoutExpired) as e:
            raise HTTPException(415, f"cannot preview this clip: {e}")
        return FileResponse(str(out), media_type="video/mp4")

    # ----------------------------- runs -----------------------------
    @app.post("/api/try/run")
    def try_run(req: TryRunReq):
        rt.start_try(req.videos, req.detector, req.vlm, req.realtime)
        return {"ok": True}

    @app.post("/api/try/stop")
    def try_stop():
        rt.runner.stop()
        return {"ok": True}

    @app.get("/api/try/frame.jpg")
    def try_frame(video: Optional[str] = None):
        """Latest annotated frame of the running clip, or the last frame of `video`'s run."""
        run = rt.runner.runs.get(video) if video else None
        jpeg = run.last_jpeg if run else rt.runner.frame_jpeg
        if jpeg is None:
            raise HTTPException(404, "no frame yet")
        return Response(jpeg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    def _run(video: str):
        run = rt.runner.runs.get(video)
        if run is None:
            raise HTTPException(404, "this clip has not been run yet")
        return run

    @app.get("/api/try/result")
    def try_result(video: str):
        return _run(video).to_json(record_json)

    @app.get("/api/try/evidence")
    def try_evidence(video: str, event_id: str):
        r = _run(video).store.get(event_id)
        path = (r.evidence_image_path or r.crop_image_path) if r else None
        if not path or not Path(path).exists():
            raise HTTPException(404, "no evidence image")
        return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.post("/api/try/verify")
    def try_verify(req: VerifyReq):
        if not rt.enable_vlm:
            raise HTTPException(400, "the VLM is disabled on this server (--no-vlm)")
        try:
            return {"events": rt.runner.start_verify(req.videos, req.event_ids)}
        except ValueError as e:
            raise HTTPException(400, str(e))
        except RuntimeError as e:
            raise HTTPException(409, str(e))

    # ----------------------------- site context, feedback, HNM -----------------------------
    @app.put("/api/site-context")
    def site_context(req: SiteContextReq):
        if not req.author.strip():
            raise HTTPException(400, "author required")
        return {"version": p.set_site_context(req.lines, req.author.strip())}

    @app.post("/api/feedback")
    def feedback(req: FeedbackReq):
        from src.hard_negative_memory import HNMRejected

        if p.hnm is None:
            raise HTTPException(400, "hard-negative memory disabled")
        r = _run(req.video).store.get(req.event_id)
        if r is None:
            raise HTTPException(404, "unknown event")
        if r.relay_rule is not None or r.relay_fired:
            raise HTTPException(400, "relay alarms cannot be marked as false alarms")
        if not r.crop_image_path or not Path(r.crop_image_path).exists():
            raise HTTPException(400, "event crop missing")
        crop = cv2.imread(r.crop_image_path)[..., ::-1].copy()
        try:
            eid = p.hnm.add_false_alarm(crop, r.candidate.bbox, r.camera_id, req.reason, req.author, req.approver,
                                        relay_rule=r.relay_rule)
        except HNMRejected as e:
            raise HTTPException(400, str(e))
        return {"entry_id": eid}

    @app.get("/api/hnm")
    def hnm_list():
        return p.hnm.list_entries() if p.hnm else []

    @app.post("/api/hnm/{entry_id}/deactivate")
    def hnm_deactivate(entry_id: str):
        if not p.hnm or not p.hnm.deactivate(entry_id):
            raise HTTPException(404, "unknown entry")
        return {"ok": True}

    # ----------------------------- benchmarks -----------------------------
    @app.get("/api/benchmarks")
    def benchmarks():
        return rt.benchmark_results()

    @app.get("/api/benchmarks/status")
    def benchmark_status():
        return rt.bench

    @app.post("/api/benchmarks/run")
    def benchmark_run(req: BenchReq):
        return {"tag": rt.start_benchmark(req.detector, req.vlm)}

    @app.post("/api/benchmarks/stop")
    def benchmark_stop():
        rt.stop_benchmark()
        return {"ok": True}

    @app.middleware("http")
    async def no_cache_html(request, call_next):
        """index.html must be revalidated so a rebuilt dashboard is picked up on reload
        (the hashed JS/CSS files under /assets can be cached)."""
        resp = await call_next(request)
        if not request.url.path.startswith(("/api/", "/assets/")):
            resp.headers["Cache-Control"] = "no-cache"
        return resp

    dist = ROOT / "dashboard" / "dist"
    if dist.exists():
        app.mount("/", StaticFiles(directory=str(dist), html=True), name="dashboard")
    return app


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-vlm", action="store_true")
    ap.add_argument("--no-hnm", action="store_true")
    ap.add_argument("--detector", choices=["yolo", "rtdetr"], default=None,
                    help="Path A backend (default: path_a.detector in config.yaml, i.e. yolo)")
    ap.add_argument("--config", default=None, help="YAML config (default: $VISD_CONFIG or config.yaml)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    if args.config:  # every load_config() call in this process (and child benchmarks) uses it
        os.environ["VISD_CONFIG"] = str(Path(args.config).resolve())
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    import uvicorn

    rt = Runtime(enable_vlm=not args.no_vlm, enable_hnm=not args.no_hnm, detector=args.detector)
    uvicorn.run(create_app(rt), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
