"""Path B: evidence builder + advisory Ollama VLM verifier (spec §6.4).

ADVISORY ONLY. This module must not import the relay module; its output only sets
notification priority and summary text. Failures return a status, never a synthetic verdict.
"""
from __future__ import annotations

import io
import logging
import time
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from .config_loader import PathBCfg
from .ingestion import FramePacket
from .schemas import BoundingBox, CandidateEvent, VLMStatus, VLMVerdict

log = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a fire and smoke triage assistant for industrial CCTV. You receive:
- images 1..N-1: close-up crops of the same region at increasing times (T-2s, T-1s, T0, in that order),
- the last image: the full camera view at T0 with a red box around that region.

Classify what is in the red-box region as one of: smoke, flame, steam, dust, exhaust, glare, fog, other_benign.
Your output is shown to a human operator. It does not control any alarm. When uncertain, say so and set is_hazardous=true.
Never tell the operator to ignore, stand down or take no action on an alarm.

SITE CONTEXT (descriptions provided by the installer):
{bulleted_site_context}

Respond ONLY with JSON matching the schema. operator_summary: one concise, actionable sentence."""

USER_PROMPT = """The detector flagged "{label}" (track score {track_score:.2f}, area growth {growth:.2f}x, normalized motion {flow:.3f}). {relay_note}
What is in the red-box region?"""

RELAY_NOTE = "A fire alarm has already been raised by the primary detector."
WARMUP_TIMEOUT_SEC = 300.0


# --------------------------------------------------------------------------------------
# Evidence
# --------------------------------------------------------------------------------------

def _downscale(img: np.ndarray, max_side: int) -> np.ndarray:
    h, w = img.shape[:2]
    s = max(h, w)
    if s <= max_side:
        return img
    f = max_side / float(s)
    return cv2.resize(img, (max(1, int(w * f)), max(1, int(h * f))), interpolation=cv2.INTER_AREA)


def _label(img: np.ndarray, text: str) -> np.ndarray:
    img = img.copy()
    cv2.rectangle(img, (0, 0), (min(img.shape[1], 12 + 11 * len(text)), 24), (0, 0, 0), -1)
    cv2.putText(img, text, (5, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def _crop(frame: np.ndarray, bbox: BoundingBox, pad_frac: float) -> np.ndarray:
    h, w = frame.shape[:2]
    bw, bh = bbox.x2 - bbox.x1, bbox.y2 - bbox.y1
    px, py = int(round(bw * pad_frac)), int(round(bh * pad_frac))
    x1, y1 = max(0, bbox.x1 - px), max(0, bbox.y1 - py)
    x2, y2 = min(w, bbox.x2 + px), min(h, bbox.y2 + py)
    return frame[y1:max(y1 + 1, y2), x1:max(x1 + 1, x2)]


def _composite(images_bgr: List[np.ndarray], height: int = 320, labels: Optional[List[str]] = None) -> np.ndarray:
    tiles = []
    for i, im in enumerate(images_bgr):
        f = height / float(im.shape[0])
        interp = cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC
        t = cv2.resize(im, (max(1, int(im.shape[1] * f)), height), interpolation=interp)
        tiles.append(_label(t, labels[i]) if labels else t)
    sep = np.full((height, 6, 3), 255, np.uint8)
    out = []
    for i, t in enumerate(tiles):
        if i:
            out.append(sep)
        out.append(t)
    return np.hstack(out)


def build_evidence(frames: List[FramePacket], bbox: BoundingBox, event_id: str, cfg: PathBCfg,
                   evidence_dir: Path) -> Tuple[List[Image.Image], str]:
    """Full-res crops (T-2s, T-1s, T0) + one context frame. Returns (PIL images, composite path)."""
    if not frames:
        raise ValueError("build_evidence needs at least one frame")
    frames = frames[-cfg.num_crop_frames:]
    t0 = frames[-1].timestamp
    imgs_bgr: List[np.ndarray] = []
    labels: List[str] = []
    for p in frames:
        imgs_bgr.append(_downscale(_crop(p.frame_bgr, bbox, cfg.crop_padding_frac), cfg.crop_max_side_px))
        dt = p.timestamp - t0
        labels.append("T0" if abs(dt) < 0.05 else f"T{dt:+.0f}s")
    ctx = frames[-1].frame_bgr.copy()
    thick = max(2, int(round(max(ctx.shape[:2]) / 300)))
    cv2.rectangle(ctx, (bbox.x1, bbox.y1), (bbox.x2, bbox.y2), (0, 0, 255), thick)
    imgs_bgr.append(_downscale(ctx, cfg.context_frame_max_side_px))
    labels.append("T0 full view")

    # The VLM gets clean images (order is stated in the prompt); time labels go on the operator
    # composite only, drawn after resizing so they never hide part of a small crop.
    evidence_dir = Path(evidence_dir)
    evidence_dir.mkdir(parents=True, exist_ok=True)
    path = evidence_dir / f"{event_id}.jpg"
    cv2.imwrite(str(path), _composite(imgs_bgr, labels=labels))
    return [Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)) for im in imgs_bgr], str(path)


# --------------------------------------------------------------------------------------
# Verifier
# --------------------------------------------------------------------------------------

def _to_jpeg_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def build_messages(images: List[Image.Image], candidate: CandidateEvent, site_context: List[str],
                   relay_event: bool) -> List[dict]:
    bullets = "\n".join(f"- {s}" for s in site_context if s and s.strip()) or "- (none provided)"
    user = USER_PROMPT.format(
        label=candidate.bbox.label,
        track_score=candidate.track_score,
        growth=candidate.physics.area_growth_ratio,
        flow=candidate.physics.mean_flow_norm,
        relay_note=RELAY_NOTE if relay_event else "",
    ).replace(" \n", "\n")
    return [
        {"role": "system", "content": SYSTEM_PROMPT.format(bulleted_site_context=bullets)},
        {"role": "user", "content": user, "images": [_to_jpeg_bytes(im) for im in images]},
    ]


ChatFn = Callable[..., object]


class PathBVLMVerifier:
    def __init__(self, cfg: PathBCfg, chat_fn: Optional[ChatFn] = None, host: Optional[str] = None):
        self.cfg = cfg
        self._warm_chat = chat_fn
        if chat_fn is None:
            import ollama

            kw = {"host": host} if host else {}
            chat_fn = ollama.Client(timeout=cfg.timeout_sec, **kw).chat
            # Separate long-timeout client for warm-up: a cold model load can take > timeout_sec, and an
            # aborted request makes Ollama abandon the load (every later call would then time out too).
            self._warm_chat = ollama.Client(timeout=WARMUP_TIMEOUT_SEC, **kw).chat
        self._chat = chat_fn

    def _call(self, messages: List[dict]):
        kwargs = dict(model=self.cfg.model_name, messages=messages, keep_alive=self.cfg.keep_alive,
                      format=VLMVerdict.model_json_schema(),
                      options={"temperature": 0.0, "num_ctx": self.cfg.num_ctx})
        try:
            return self._chat(think=False, **kwargs)  # instruct models: no reasoning text
        except TypeError:
            return self._chat(**kwargs)
        except Exception as e:  # models without a thinking mode may reject the flag
            if "think" in str(e).lower():
                return self._chat(**kwargs)
            raise

    def warmup(self) -> bool:
        """Load the model (text-only, tiny output). Called once on the worker thread; never on Path A."""
        t0 = time.perf_counter()
        try:
            self._warm_chat(model=self.cfg.model_name, messages=[{"role": "user", "content": "Reply with OK."}],
                       keep_alive=self.cfg.keep_alive, options={"num_predict": 2, "num_ctx": self.cfg.num_ctx})
            log.info("VLM %s warm-up done in %.1f s", self.cfg.model_name, time.perf_counter() - t0)
            return True
        except Exception as e:
            log.warning("VLM warm-up failed: %r", e)
            return False

    def verify(self, images: List[Image.Image], candidate: CandidateEvent, site_context: List[str]
               ) -> Tuple[VLMStatus, Optional[VLMVerdict], float]:
        t0 = time.perf_counter()
        messages = build_messages(images, candidate, site_context, candidate.relay_rule is not None)
        try:
            resp = self._call(messages)
        except Exception as e:
            ms = (time.perf_counter() - t0) * 1000
            if _is_timeout(e) or ms >= self.cfg.timeout_sec * 1000:
                log.warning("VLM timeout after %.0f ms (%s)", ms, type(e).__name__)
                return VLMStatus.TIMEOUT, None, ms
            log.warning("VLM error: %r", e)
            return VLMStatus.ERROR, None, ms
        ms = (time.perf_counter() - t0) * 1000
        try:
            content = _content_of(resp)
            verdict = VLMVerdict.model_validate_json(_strip_fences(content))
        except Exception as e:
            log.warning("VLM invalid output: %r", e)
            return VLMStatus.INVALID_OUTPUT, None, ms
        return VLMStatus.OK, verdict, ms


def _content_of(resp) -> str:
    msg = getattr(resp, "message", None)
    if msg is None and isinstance(resp, dict):
        msg = resp.get("message")
    if msg is None:
        raise ValueError("no message in response")
    content = getattr(msg, "content", None)
    if content is None and isinstance(msg, dict):
        content = msg.get("content")
    if not isinstance(content, str):
        raise ValueError("no content in response")
    return content


def _strip_fences(s: str) -> str:
    s = s.strip()
    if s.startswith("```"):
        s = s.split("\n", 1)[1] if "\n" in s else s
        s = s.rsplit("```", 1)[0]
    return s.strip()


def _is_timeout(e: Exception) -> bool:
    name = type(e).__name__.lower()
    if "timeout" in name:
        return True
    try:
        import httpx

        return isinstance(e, httpx.TimeoutException)
    except Exception:  # pragma: no cover
        return False
