"""Governed hard-negative memory (spec §6.3). ADVISORY ONLY: affects operator notifications.

This module must never import or reach the relay. It only answers "does this pre-alarm crop
look like an approved, unexpired nuisance at the same camera position?".
"""
from __future__ import annotations

import json
import logging
import os
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from .config_loader import HNMCfg
from .schemas import BoundingBox, RelayRule, iou_xyxy

log = logging.getLogger(__name__)

try:  # FAISS is optional; NumPy cosine similarity is the fallback.
    import faiss  # type: ignore
except Exception:  # pragma: no cover
    faiss = None

EmbedFn = Callable[[np.ndarray], np.ndarray]
DAY = 86400.0


class HNMRejected(ValueError):
    """Raised when a governance rule rejects a new hard-negative entry."""


def tight_crop_rgb(frame_bgr: np.ndarray, bbox: BoundingBox, pad_frac: float) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    bw, bh = bbox.x2 - bbox.x1, bbox.y2 - bbox.y1
    px, py = int(round(bw * pad_frac)), int(round(bh * pad_frac))
    x1, y1 = max(0, bbox.x1 - px), max(0, bbox.y1 - py)
    x2, y2 = min(w, bbox.x2 + px), min(h, bbox.y2 + py)
    crop = frame_bgr[y1:max(y1 + 1, y2), x1:max(x1 + 1, x2)]
    return np.ascontiguousarray(crop[..., ::-1])


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


class OpenCLIPEmbedder:
    """Lazy OpenCLIP image embedder (L2-normalized float32)."""

    def __init__(self, model_name: str, pretrained: str):
        import open_clip
        import torch

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
        self.model.eval().to(self.device)

    def __call__(self, crop_rgb: np.ndarray) -> np.ndarray:
        from PIL import Image

        img = self.preprocess(Image.fromarray(crop_rgb)).unsqueeze(0).to(self.device)
        with self.torch.no_grad():
            v = self.model.encode_image(img).float().cpu().numpy()[0]
        return (v / (np.linalg.norm(v) + 1e-12)).astype(np.float32)


class HardNegativeMemory:
    def __init__(self, cfg: HNMCfg, storage_dir: Path, log_dir: Path, embed_fn: Optional[EmbedFn] = None,
                 clock: Callable[[], float] = time.time):
        self.cfg = cfg
        self.dir = Path(storage_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.log_path = Path(log_dir) / "hnm_suppressions.jsonl"
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._embed_fn = embed_fn
        self._clock = clock
        self._lock = threading.RLock()
        self.entries: List[Dict] = []
        self.vectors: Optional[np.ndarray] = None  # (N, D) row i <-> entries[i]
        self._index = None
        self._load()

    # ----------------------------- embedding -----------------------------
    def _embedder(self) -> EmbedFn:
        if self._embed_fn is None:
            self._embed_fn = OpenCLIPEmbedder(self.cfg.embedder_model, self.cfg.embedder_pretrained)
        return self._embed_fn

    def embed_crop(self, crop_rgb: np.ndarray) -> np.ndarray:
        v = np.asarray(self._embedder()(crop_rgb), dtype=np.float32).reshape(-1)
        return v / (np.linalg.norm(v) + 1e-12)

    # ----------------------------- persistence -----------------------------
    @property
    def _meta_path(self) -> Path:
        return self.dir / "metadata.json"

    @property
    def _vec_path(self) -> Path:
        return self.dir / ("index.faiss" if faiss is not None else "vectors.npy")

    def _rebuild_index(self) -> None:
        self._index = None
        if faiss is not None and self.vectors is not None and len(self.vectors):
            self._index = faiss.IndexFlatIP(self.vectors.shape[1])
            self._index.add(self.vectors)

    def _load(self) -> None:
        if self._meta_path.exists():
            self.entries = json.loads(self._meta_path.read_text(encoding="utf-8"))
        if self.entries and self._vec_path.exists():
            if faiss is not None:
                idx = faiss.read_index(str(self._vec_path))
                self.vectors = idx.reconstruct_n(0, idx.ntotal).astype(np.float32)
            else:
                self.vectors = np.load(self._vec_path).astype(np.float32)
            if len(self.vectors) != len(self.entries):
                log.error("HNM index/metadata mismatch (%d vs %d); ignoring store", len(self.vectors), len(self.entries))
                self.entries, self.vectors = [], None
        self._rebuild_index()

    def _persist(self) -> None:
        if self.vectors is not None and len(self.vectors):
            if faiss is not None:
                data = faiss.serialize_index(self._index).tobytes()
            else:
                import io
                buf = io.BytesIO()
                np.save(buf, self.vectors)
                data = buf.getvalue()
            _atomic_write_bytes(self._vec_path, data)
        _atomic_write_bytes(self._meta_path, json.dumps(self.entries, indent=2).encode("utf-8"))

    # ----------------------------- queries -----------------------------
    def _search(self, v: np.ndarray, k: int) -> List[Tuple[int, float]]:
        if self.vectors is None or not len(self.vectors):
            return []
        k = min(k, len(self.vectors))
        if self._index is not None:
            scores, idx = self._index.search(v.reshape(1, -1), k)
            return [(int(i), float(s)) for i, s in zip(idx[0], scores[0]) if i >= 0]
        sims = self.vectors @ v
        top = np.argsort(-sims)[:k]
        return [(int(i), float(sims[i])) for i in top]

    def is_known_false_alarm(self, crop_rgb: np.ndarray, bbox: BoundingBox, camera_id: str
                             ) -> Tuple[bool, Optional[str], float]:
        with self._lock:
            if not self.entries:
                return False, None, 0.0
            v = self.embed_crop(crop_rgb)
            now = self._clock()
            # Top-5 neighbours per spec; widened when other cameras could crowd the result.
            k = max(5, min(len(self.entries), 5 * max(1, len({e["camera_id"] for e in self.entries}))))
            best_sim = 0.0
            for i, sim in self._search(v, k):
                e = self.entries[i]
                if e["camera_id"] != camera_id:
                    continue
                best_sim = max(best_sim, sim)
                if not e["active"] or now >= e["expires_ts"] or sim < self.cfg.similarity_threshold:
                    continue
                if iou_xyxy(tuple(e["bbox"]), bbox.as_xyxy()) < self.cfg.spatial_iou_threshold:
                    continue
                e["match_count"] = int(e.get("match_count", 0)) + 1
                self._persist()
                self._append_log({"ts": now, "entry_id": e["id"], "camera_id": camera_id,
                                  "similarity": sim, "bbox": list(bbox.as_xyxy())})
                return True, e["id"], sim
            return False, None, best_sim

    def _append_log(self, row: Dict) -> None:
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

    # ----------------------------- governance -----------------------------
    def add_false_alarm(self, crop_rgb: np.ndarray, bbox: BoundingBox, camera_id: str, reason: str,
                        author: str, approver: Optional[str], relay_rule: Optional[RelayRule] = None) -> str:
        if relay_rule is not None:
            raise HNMRejected("Relay alarms cannot be marked as false alarms in hard-negative memory")
        if self.cfg.require_approver and not (approver and approver.strip()):
            raise HNMRejected("An approver is required to add a hard-negative entry")
        if not (author and author.strip()):
            raise HNMRejected("An author is required")
        with self._lock:
            n_cam = sum(1 for e in self.entries if e["camera_id"] == camera_id and e["active"])
            if n_cam >= self.cfg.max_entries_per_camera:
                raise HNMRejected(f"Camera {camera_id} already has {n_cam} active entries (cap reached)")
            v = self.embed_crop(crop_rgb)
            now = self._clock()
            entry = {
                "id": uuid.uuid4().hex[:12], "camera_id": camera_id, "bbox": list(bbox.as_xyxy()),
                "label_reason": reason, "author": author, "approver": approver,
                "created_ts": now, "expires_ts": now + self.cfg.default_ttl_days * DAY,
                "active": True, "match_count": 0,
            }
            self.vectors = v.reshape(1, -1) if self.vectors is None else np.vstack([self.vectors, v.reshape(1, -1)])
            self.entries.append(entry)
            self._rebuild_index()
            self._persist()
            return entry["id"]

    def deactivate(self, entry_id: str) -> bool:
        with self._lock:
            for e in self.entries:
                if e["id"] == entry_id:
                    e["active"] = False
                    self._persist()
                    return True
            return False

    def list_entries(self, camera_id: Optional[str] = None) -> List[Dict]:
        with self._lock:
            return [dict(e) for e in self.entries if camera_id is None or e["camera_id"] == camera_id]
