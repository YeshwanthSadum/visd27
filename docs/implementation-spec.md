# Implementation Specification: VISD27 reference pipeline (v1.1)

> **Purpose:** A self-contained engineering specification for a laptop-runnable Proof of Concept (POC) of the **VISD27 Dual-Path Video Smoke & Fire Detection System**. It is written so a developer or AI coding agent can implement the repository end-to-end without ambiguity.
>
> **v1.1 changes:**
> * Path B (VLM) and hard-negative memory are advisory only: they never set `relay_fired`.
> * The relay fires before any VLM call.
> * Added a fixed sustained-candidate relay rule (R2) to Path A.
> * Per-track debounce and an async VLM worker.
> * The VLM gets full-resolution crops instead of a downscaled 2×2 grid.
> * Normalized, direction-agnostic physics gate.
> * Latching relay instead of a cooldown.
> * Governed hard-negative memory.
> * Event-level evaluation with time-to-detection and held-out splits.
> * A licensing section.

---

## 1. Project Overview & Scope

The POC implements the VISD27 software architecture on prerecorded surveillance videos (`.mp4`) or local RTSP streams:

1. **Ingestion & Ring Buffer:** decodes at source rate, samples frames at `3 FPS` for the detector, and keeps a rolling 10-second buffer.
2. **Path A (alarm path: frozen detector + fixed rules):** a **YOLO11s** fire/smoke detector, an IoU tracker with a **track-level score**, and a **temporal physics gate** (persistence, robust area growth, normalized optical flow). Two fixed relay rules: **R1 high-confidence** and **R2 sustained**. Only Path A can fire the (mocked) fire relay. The detector is a learned, probabilistic model, so Path A can still miss fires or raise false alarms. What separates it from Path B is that its weights are frozen and versioned, its output is bounded (boxes + uncalibrated confidence scores), and every step after the detector is a hand-written rule with unit tests. Given the same frames, weights and config, it returns the same decision.
3. **Hard-Negative Memory (Advisory):** **OpenCLIP** embeddings + **FAISS** (or NumPy cosine similarity) to suppress recurring nuisance **notifications**, with governance (approver, TTL, cap, log).
4. **Path B (Advisory Edge VLM):** a local VLM (**Qwen3-VL 4B Instruct** via Ollama) on full-resolution candidate crops plus one context frame, conditioned on plain-English site context. It returns a Pydantic-validated JSON verdict that sets notification priority and summary text only. It runs in a background worker, once per track.
5. **Operator UI & Evaluation Harness:** a **React + FastAPI** dashboard and an offline, event-level benchmark.

### 1.1 Safety Invariants (Must Enforce in Code and Tests)

* **INV-1:** `relay_fired` is set **only** by Path A rules R1/R2. Neither `PathBVLMVerifier` nor `HardNegativeMemory` may set, clear, or delay it. Enforce this structurally: the relay object is not passed to, or reachable from, Path B or HNM code.
* **INV-2:** For R1/R2 triggers, `relay.trigger_relay()` is called **before** any Path B or HNM work is queued for that event.
* **INV-3:** A Path B timeout, exception, or invalid output never changes relay state. The notification is marked `unverified`.
* **INV-4:** The relay **latches** once fired and stays asserted until an explicit `reset()`. No cooldown applies to the fire relay.
* **INV-5:** Every Path A relay alarm is shown in the UI as an alarm, regardless of the Path B verdict. Disagreement is shown as an annotation.

**Scope note:** the POC runs on compressed video at 3 FPS. It does **not** implement a ≥25 FPS flame-flicker front end or thermal fusion, so POC results say nothing about flame-flicker performance or approval readiness.

---

## 2. Repository Structure

```text
visd27/
├── config.yaml                  # All tunable thresholds, model names, and site context (docs/configuration.md)
├── requirements.txt             # Python dependencies
├── README.md                    # Overview, setup, usage, licence notes
├── data/
│   ├── cctv/visifire/           # CCTV benchmark clips (scripts/download_assets.py)
│   ├── sample_videos/           # Web/stock .mp4 clips (scripts/download_assets.py)
│   ├── hard_negatives/          # Persisted FAISS index + metadata.json
│   └── logs/                    # relay_events.jsonl, alerts.jsonl, eval_* results
│       ├── crops/               # {event_id}.jpg full-res candidate crop at event time
│       └── evidence/            # {event_id}.jpg composite shown to VLM/operator
├── models/
│   ├── firedetect-11s.pt        # YOLO11s fire/smoke weights (demo only, see §10)
│   └── fire_rtdetr.pt           # RT-DETR-L fire/smoke weights (demo only, see §10)
├── src/
│   ├── __init__.py
│   ├── schemas.py               # Pydantic data contracts
│   ├── config_loader.py         # YAML config loader + validation
│   ├── ingestion.py             # Video/RTSP reader + sampler + RingBuffer
│   ├── path_a_detector.py       # Detector (YOLO11s / RT-DETR-L) + tracker + physics gate + relay rules
│   ├── hard_negative_memory.py  # OpenCLIP embedder + governed similarity store
│   ├── path_b_vlm.py            # Evidence builder + Ollama VLM verifier
│   ├── vlm_worker.py            # Background queue, one request per track, drops stale work
│   ├── relay_mock.py            # Latching hardware relay simulator
│   └── pipeline.py              # Orchestrator (Path A sync, Path B async)
├── ui/
│   ├── server.py                # FastAPI backend, serves dashboard/dist
│   ├── try_runs.py              # Run queue for the Try tab
│   └── media.py                 # Previews, thumbnails, H.264 transcoding
├── dashboard/                   # React + Vite operator dashboard (see §7)
├── eval/
│   ├── manifest_cctv.csv        # Main CCTV benchmark manifest
│   ├── manifest.csv             # Web/stock clips (smoke test)
│   ├── manifest.example.csv
│   └── benchmark.py
├── scripts/
│   ├── download_assets.py       # Fetch weights and clips
│   ├── smoke_run.py             # Headless run on a file or stream
│   ├── hnm_check.py             # Hard-negative memory acceptance check
│   └── start_dashboard.bat      # Windows launcher
└── tests/
    ├── conftest.py
    ├── test_config.py
    ├── test_physics_gate.py
    ├── test_tracker.py
    ├── test_hard_negative_memory.py
    ├── test_safety_invariant.py
    └── test_relay_mock.py
```

---

## 3. Environment & Model Setup

### 3.1 Python Dependencies (`requirements.txt`)

Target **Python 3.10+**. Pin exact versions after first successful install (`pip freeze`).

```text
ultralytics>=8.3.0
opencv-python>=4.10.0
numpy>=1.26.0
pydantic>=2.7.0
pyyaml>=6.0.1
pillow>=10.3.0
ollama>=0.4.0
open-clip-torch>=2.26.0
faiss-cpu>=1.8.0
fastapi>=0.110
uvicorn[standard]>=0.29
python-multipart>=0.0.9
httpx>=0.27
pytest>=8.0.0
huggingface_hub>=0.23.0
imageio-ffmpeg       # bundled ffmpeg: H.264 previews of .avi clips in the dashboard
```

### 3.2 Models

1. **Path A detector (YOLO11s fire/smoke):**
   * Demo weights: `firedetect-11s.pt` from Hugging Face `leeyunjai/yolo11-firedetect` into `models/`. The model card lists no licence, training data or metrics, so use these weights **for the demo only** and report no performance claims from them.
   * Alternative: any Ultralytics model trained on D-Fire. Read class names dynamically from `model.names` and normalize them with `LABEL_MAP` (§5).
2. **Path B VLM (Ollama ≥ 0.12.7, required for Qwen3-VL):**
   ```bash
   ollama pull qwen3-vl:4b-instruct   # Recommended. Pin the *instruct* tag; thinking variants
                                      # emit reasoning text that conflicts with strict JSON output.
   ollama pull qwen3-vl:2b-instruct   # Fallback for 8 GB RAM laptops
   ollama pull qwen2.5vl:3b           # Alternative baseline
   ```
   **Latency expectation:** on a CPU-only laptop, a 4B VLM with several images can take 10–60 s per call. Use a GPU or Apple Silicon for interactive demos. The pipeline must stay responsive regardless (§6.6).
3. **Hard-negative embedder:** `open-clip-torch`, `ViT-B-32` with `laion2b_s34b_b79k` (or `MobileCLIP-S1`).

---

## 4. Configuration Schema (`config.yaml`)

```yaml
camera_id: "cam01"

ingestion:
  target_fps: 3
  ring_buffer_seconds: 10          # maxlen = target_fps * ring_buffer_seconds = 30

path_a:
  model_path: "models/firedetect-11s.pt"
  imgsz: 640
  detect_conf: 0.25                # Minimum detector confidence to create/extend a track
  iou_match_threshold: 0.25        # Loose IoU because smoke drifts/expands
  track_expiry_sec: 2.0            # Drop tracks unseen for longer than this
  persistence_window_sec: 3.0
  min_persistence_frames: 5        # Out of ~9 frames in 3 s at 3 FPS
  track_score_top_k: 3             # Track score = mean of top-k confidences in window
  # "Physics gate": hand-tuned motion/growth heuristics (normalized, direction-agnostic), not a physical model
  min_area_growth_ratio: 1.15      # median(last third) / median(first third) of box areas
  min_flow_norm: 0.010             # mean flow magnitude / bbox diagonal, per sampled frame
  min_upward_flow_norm: 0.005      # mean (-dy) / bbox diagonal
  # Relay rules: fixed thresholds on the track score (only Path A can fire the relay)
  relay_rules:
    r1_high_conf_score: 0.80       # R1: track score >= this and gate passed
    r2_low_conf_score: 0.40        # R2: track score >= this continuously ...
    r2_sustain_sec: 20.0           # ... for at least this long with gate passed
  pre_alarm_score: 0.25            # Track score at which an operator pre-alarm notification is raised

hard_negative_memory:
  storage_dir: "data/hard_negatives"
  embedder_model: "ViT-B-32"
  embedder_pretrained: "laion2b_s34b_b79k"
  crop_padding_frac: 0.05          # Tight crop: avoid embedding the background
  similarity_threshold: 0.88
  spatial_iou_threshold: 0.30
  default_ttl_days: 30
  max_entries_per_camera: 50
  require_approver: true

path_b_vlm:
  provider: "ollama"
  model_name: "qwen3-vl:4b-instruct"
  timeout_sec: 30
  num_crop_frames: 3               # Full-res crops at T-2s, T-1s, T0
  crop_padding_frac: 0.50          # Generous padding so the VLM sees local context
  crop_max_side_px: 512
  context_frame_max_side_px: 768   # One downscaled full frame with the box drawn
  max_queue: 4                     # Older pending requests are dropped (stale)
  site_context:
    - "White steam vents from the boiler pipe at the left of the image during normal operation."
    - "Dark grey or black smoke near electrical panels or vehicles is critical."
    - "Headlights and lens flare from the loading dock are common at night."

notifications:
  cooldown_sec: 15.0               # Applies to operator notifications only, never to the relay

relay_mock:
  log_path: "data/logs/relay_events.jsonl"
```

`config_loader.py` must validate:
* `r1_high_conf_score > r2_low_conf_score >= pre_alarm_score >= detect_conf`;
* `min_persistence_frames <= target_fps * persistence_window_sec`;
* the `ollama` model tag does not contain `thinking`.

Site context is phrased as **descriptions of the site**, not as "ignore X" commands. It only affects how the VLM describes and prioritizes notifications.

---

## 5. Data Contracts (`src/schemas.py`)

```python
from enum import Enum
from typing import List, Optional
from pydantic import BaseModel, Field
import time

class HazardType(str, Enum):
    SMOKE = "smoke"
    FLAME = "flame"
    STEAM = "steam"
    DUST = "dust"
    EXHAUST = "exhaust"
    GLARE = "glare"
    FOG = "fog"
    OTHER_BENIGN = "other_benign"

# Normalize detector class names to HazardType values.
LABEL_MAP = {"fire": "flame", "flame": "flame", "smoke": "smoke"}

class RelayRule(str, Enum):
    R1_HIGH_CONFIDENCE = "R1_HIGH_CONFIDENCE"
    R2_SUSTAINED = "R2_SUSTAINED"

class AlertDecision(str, Enum):
    # Alarm path (Path A only)
    RELAY_ALARM = "RELAY_ALARM"
    # Operator notifications (advisory)
    PRE_ALARM_VLM_CONFIRMED = "PRE_ALARM_VLM_CONFIRMED"
    PRE_ALARM_UNVERIFIED = "PRE_ALARM_UNVERIFIED"          # VLM pending, timed out or invalid
    NOTIFICATION_SUPPRESSED_HNM = "NOTIFICATION_SUPPRESSED_HNM"
    NOTIFICATION_DEPRIORITIZED_VLM = "NOTIFICATION_DEPRIORITIZED_VLM"

class VLMStatus(str, Enum):
    PENDING = "pending"
    OK = "ok"
    TIMEOUT = "timeout"
    INVALID_OUTPUT = "invalid_output"
    ERROR = "error"
    DROPPED_STALE = "dropped_stale"

class BoundingBox(BaseModel):
    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float
    label: str  # Normalized via LABEL_MAP: "smoke" or "flame"

    @property
    def area(self) -> int:
        return max(0, self.x2 - self.x1) * max(0, self.y2 - self.y1)

    @property
    def diagonal(self) -> float:
        return float(((self.x2 - self.x1) ** 2 + (self.y2 - self.y1) ** 2) ** 0.5)

class PhysicsMetrics(BaseModel):
    persisted_frames: int
    area_growth_ratio: float        # Robust: median(last third) / median(first third)
    mean_flow_norm: float           # Flow magnitude / bbox diagonal
    mean_upward_flow_norm: float    # (-dy) / bbox diagonal; positive = upward
    passed_physics_gate: bool

class CandidateEvent(BaseModel):
    event_id: str
    track_id: int
    camera_id: str
    timestamp: float = Field(default_factory=time.time)
    frame_index: int
    bbox: BoundingBox               # Latest box
    track_score: float              # Mean of top-k confidences in window
    physics: PhysicsMetrics
    relay_rule: Optional[RelayRule] = None   # Set by Path A only
    sustained_sec: float = 0.0

class VLMVerdict(BaseModel):
    is_hazardous: bool
    hazard_type: HazardType
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning: str
    operator_summary: str

class AlertRecord(BaseModel):
    event_id: str
    track_id: int
    camera_id: str
    timestamp: float
    decision: AlertDecision
    relay_fired: bool               # Copied from Path A; never written by Path B/HNM
    relay_rule: Optional[RelayRule] = None
    candidate: CandidateEvent
    vlm_status: VLMStatus = VLMStatus.PENDING
    vlm_verdict: Optional[VLMVerdict] = None
    vlm_disagrees_with_relay: bool = False
    hnm_matched_id: Optional[str] = None
    hnm_similarity: Optional[float] = None
    crop_image_path: Optional[str] = None
    evidence_image_path: Optional[str] = None
    path_a_latency_ms: float
    vlm_latency_ms: Optional[float] = None
```

---

## 6. Module-by-Module Implementation Specs

### 6.1 `src/ingestion.py`

* **`FramePacket`** dataclass: `frame_index: int`, `timestamp: float` (video time in seconds, from `CAP_PROP_POS_MSEC`), `frame_bgr: np.ndarray`.
* **`RingBuffer`** wraps `collections.deque(maxlen=maxlen)`:
  * `push(packet)`;
  * `get_at_offsets(offsets_sec: List[float]) -> List[FramePacket]`: for each offset (e.g., `[-2, -1, 0]`), returns the packet whose timestamp is closest to `latest.timestamp + offset`. Returns fewer packets if the history is too short.
* **`stream_video(source, target_fps=3) -> Iterator[FramePacket]`:**
  * opens `.mp4` or `rtsp://` via `cv2.VideoCapture`;
  * uses timestamp-based sampling (`emit when ts >= next_emit_ts`) rather than `round(source_fps/target_fps)`, so variable-FPS sources and RTSP work;
  * if `CAP_PROP_FPS` is 0 or NaN, falls back to wall-clock timestamps.

### 6.2 `src/path_a_detector.py`

**`PathADetector`**
* Loads `YOLO(cfg.model_path)` once.
* Tracks: `TrackState(track_id, history: deque[(timestamp, bbox)], created_ts, last_seen_ts, sustained_since_ts: Optional[float], relay_rule_emitted: Optional[RelayRule], pre_alarm_emitted: bool)`.

**`process_frame(packet, prev_packet) -> List[CandidateEvent]`:**
1. Run YOLO with `conf=cfg.detect_conf`, `imgsz=cfg.imgsz`, `verbose=False`. Normalize labels with `LABEL_MAP`.
2. **Association:** greedy matching by descending IoU, same label only, `IoU >= iou_match_threshold`. Before matching, merge overlapping detections of the same label (IoU > 0.5) so that fragmented smoke boxes do not spawn duplicate tracks. Unmatched detections start new tracks. Expire tracks with `now - last_seen_ts > track_expiry_sec`.
3. **Track score:** mean of the top-k confidences among history entries within `persistence_window_sec`.
4. **Physics gate:**
   * `persisted_frames`: history entries inside the window.
   * `area_growth_ratio`: split the window's areas into thirds; `median(last) / max(1, median(first))`. Medians resist single-frame jitter.
   * Optical flow: crop `prev_packet.frame_bgr` and `packet.frame_bgr` to the current bbox with 10% padding, convert to grayscale, and run `cv2.calcOpticalFlowFarneback`. Then compute `mean_flow_norm = mean(hypot(dx, dy)) / bbox.diagonal` and `mean_upward_flow_norm = -mean(dy) / bbox.diagonal`.
   * `passed_physics_gate = persisted_frames >= min_persistence_frames and (area_growth_ratio >= min_area_growth_ratio or mean_flow_norm >= min_flow_norm or mean_upward_flow_norm >= min_upward_flow_norm)`.
   * The gate is direction-agnostic on purpose: smoke under a ceiling or in wind moves sideways.
5. **Relay rules (fixed thresholds):**
   * **R1:** `passed_physics_gate and track_score >= r1_high_conf_score`.
   * **R2:** while `passed_physics_gate and track_score >= r2_low_conf_score`, keep `sustained_since_ts`; reset it to `None` when the condition fails. Fire when `now - sustained_since_ts >= r2_sustain_sec`.
6. **Emission (per-track debounce):** a track emits a `CandidateEvent` **only on state transitions**:
   * the first time it reaches `pre_alarm_score` with the gate passed (`relay_rule=None`);
   * the first time R1 or R2 fires (`relay_rule` set).

   No other per-frame events are emitted. Upgrades (pre-alarm to relay) emit a new event referencing the same `track_id`.

> **Note:** the detector's confidence is not calibrated. Before using R1/R2 thresholds for any claim, fit a temperature-scaling or isotonic calibration on held-out data (`eval/benchmark.py --calibrate`) and apply it to frame confidences.

### 6.3 `src/hard_negative_memory.py`

**`HardNegativeMemory`** (advisory: notifications only)
* Loads the OpenCLIP model and transforms on CPU/MPS/CUDA.
* Persists `index.faiss` (IndexFlatIP on L2-normalized vectors) and `metadata.json`. Each entry holds `{id, camera_id, bbox, label_reason, author, approver, created_ts, expires_ts, active}`.
* **`embed_crop(crop_rgb: np.ndarray) -> np.ndarray`:** L2-normalized float32 embedding of a **tight** crop (`crop_padding_frac`).
* **`is_known_false_alarm(crop_rgb, bbox, camera_id) -> Tuple[bool, Optional[str], float]`:**
  * searches the top 5 neighbours;
  * a match needs `active`, `now < expires_ts`, `score >= similarity_threshold`, the same `camera_id`, and `IoU(bbox, entry.bbox) >= spatial_iou_threshold`;
  * every match is appended to `data/logs/hnm_suppressions.jsonl`.
* **`add_false_alarm(crop_rgb, bbox, camera_id, reason, author, approver) -> str`:**
  * rejects the entry if `require_approver` and no approver is given;
  * rejects it if the camera is at `max_entries_per_camera`;
  * sets `expires_ts = now + default_ttl_days`;
  * persists immediately with an atomic write (temp file + rename).
* **`deactivate(entry_id)`** and **`list_entries(camera_id)`** for review.
* Only `pre_alarm` events (`relay_rule is None`) may be marked. The UI and the API must reject marking a relay alarm.

### 6.4 `src/path_b_vlm.py`

**`build_evidence(frames: List[FramePacket], bbox, event_id) -> Tuple[List[PIL.Image], str]`:**
* For each frame (T−2 s, T−1 s, T0), cut a **full-resolution crop** around `bbox` with `crop_padding_frac` padding, then downscale only if the longest side exceeds `crop_max_side_px`.
* Add one context image: the T0 full frame downscaled to `context_frame_max_side_px`, with a red box drawn.
* Draw a time label on each image.
* Save a composite to `data/logs/evidence/{event_id}.jpg` for the UI and audit.
* Return the separate images: Ollama accepts several images per message, and separate images keep more pixels than a grid.

**`PathBVLMVerifier.verify(images, candidate, site_context) -> Tuple[VLMStatus, Optional[VLMVerdict], float]`:**
* Calls `ollama.chat(model=cfg.model_name, messages=[...], format=VLMVerdict.model_json_schema(), options={"temperature": 0.0})` under `timeout_sec`.
* Validates with `VLMVerdict.model_validate_json(response.message.content)`.
* On timeout, invalid JSON or any exception, returns the matching `VLMStatus` with `verdict=None`. There is **no** synthetic "hazardous" fallback verdict, because the relay never depends on Path B and the UI shows `unverified` instead.
* This module must not import `relay_mock`. Add a test that checks this.

#### VLM Prompt Template

```text
SYSTEM:
You are a fire and smoke triage assistant for industrial CCTV. You receive:
- images 1..N: close-up crops of the same region at increasing times (labels T-2s, T-1s, T0),
- the last image: the full camera view at T0 with a red box around that region.

Classify what is in the red-box region as one of: smoke, flame, steam, dust, exhaust, glare, fog, other_benign.
Your output is shown to a human operator. It does not control any alarm. When uncertain, say so and set is_hazardous=true.

SITE CONTEXT (descriptions provided by the installer):
{bulleted_site_context}

Respond ONLY with JSON matching the schema. operator_summary: one concise, actionable sentence.

USER:
The detector flagged "{label}" (track score {track_score:.2f}, area growth {growth:.2f}x, normalized motion {flow:.3f}). {relay_note}
What is in the red-box region?
```

Here `{relay_note}` is `"A fire alarm has already been raised by the primary detector."` for relay events and empty otherwise.

### 6.5 `src/relay_mock.py`

**`HardwareRelayMock`** (latching):
* State: `asserted: bool`, `first_event_id`, `asserted_ts`.
* **`trigger_relay(record: AlertRecord) -> None`:**
  * if not asserted, sets `asserted=True` and prints `[RELAY_1_FIRE_ALARM = TRUE] {event_id} | {relay_rule}`;
  * always appends the record to `relay_events.jsonl`, so later triggers are logged as `already_asserted`.
  * There is no cooldown.
* **`reset(operator: str) -> None`:** de-asserts and logs the reset.
* **`trigger_relay` accepts only records whose `relay_rule` is not None.** Otherwise it raises `ValueError`.

### 6.6 `src/vlm_worker.py` & `src/pipeline.py`

**`VLMWorker`:**
* runs in a background thread;
* uses a bounded queue (`max_queue`); when full, drops the **oldest** pending request and records `DROPPED_STALE`;
* makes at most one in-flight request per `track_id`, and never sends a second request for a track that already has a verdict unless the event is upgraded to a relay alarm;
* delivers results through a callback that **only** updates `vlm_status`, `vlm_verdict`, `vlm_latency_ms`, `decision` (for pre-alarms) and `vlm_disagrees_with_relay`.

**`Pipeline.handle_candidate(candidate, ring_buffer)`:**

```python
t0 = time.perf_counter()
latest = ring_buffer.latest()
crop_path = save_full_res_crop(latest, candidate.bbox, candidate.event_id)

# ---------------- Alarm path (Path A only, synchronous) ----------------
if candidate.relay_rule is not None:
    record = AlertRecord(..., decision=AlertDecision.RELAY_ALARM,
                         relay_fired=True, relay_rule=candidate.relay_rule,
                         crop_image_path=crop_path,
                         path_a_latency_ms=ms_since(t0))
    relay.trigger_relay(record)          # INV-2: before any Path B / HNM work
    alerts.publish(record)               # INV-5: always shown as an alarm
    # Advisory enrichment only; the callback may annotate but never touches relay state.
    vlm_worker.submit(record, ring_buffer.get_at_offsets([-2, -1, 0]))
    return record

# ---------------- Operator pre-alarm (advisory) ----------------
matched, hnm_id, sim = hnm.is_known_false_alarm(load_tight_crop(latest, candidate.bbox),
                                                candidate.bbox, candidate.camera_id)
if matched:
    record = AlertRecord(..., decision=AlertDecision.NOTIFICATION_SUPPRESSED_HNM,
                         relay_fired=False, hnm_matched_id=hnm_id, hnm_similarity=sim,
                         crop_image_path=crop_path, path_a_latency_ms=ms_since(t0))
    alerts.publish(record)               # Recorded and visible (collapsed), not deleted
    return record

record = AlertRecord(..., decision=AlertDecision.PRE_ALARM_UNVERIFIED,
                     relay_fired=False, crop_image_path=crop_path,
                     path_a_latency_ms=ms_since(t0))
alerts.publish(record)                   # Operator sees it immediately
vlm_worker.submit(record, ring_buffer.get_at_offsets([-2, -1, 0]))
return record

# VLM callback (runs later, on worker thread):
def on_vlm_result(record, status, verdict, latency_ms):
    record.vlm_status, record.vlm_verdict, record.vlm_latency_ms = status, verdict, latency_ms
    if record.decision == AlertDecision.RELAY_ALARM:
        record.vlm_disagrees_with_relay = bool(verdict and not verdict.is_hazardous)
    elif status == VLMStatus.OK:
        record.decision = (AlertDecision.PRE_ALARM_VLM_CONFIRMED if verdict.is_hazardous
                           else AlertDecision.NOTIFICATION_DEPRIORITIZED_VLM)
    # else: stays PRE_ALARM_UNVERIFIED
    alerts.update(record)                # relay_fired is never modified here
```

Path A frame processing must never block on the VLM. If Path A processing per frame exceeds `1000 / target_fps` ms, log a deadline-miss warning.

---

## 7. Operator Dashboard (`dashboard/` + `ui/server.py`)

A **React + TypeScript** single-page app (Vite, built with `npm run build` into `dashboard/dist/`) served by a **FastAPI** backend (`ui/server.py`). For development, `npm run dev` serves the UI on port 5173 and proxies `/api` to the backend on port 8000. The backend allows one GPU job at a time (detection run, VLM pass or benchmark), and busy controls say why they are disabled.

**Try tab** (`components/Try.tsx`, `components/try/*`), three columns:

1. **Clips** (`ClipList.tsx`): CCTV clips (`data/cctv/visifire/`), web clips (`data/sample_videos/`) and uploads (drag-and-drop files or a folder; the sub-folder name becomes the camera id; uploads live in a temporary folder deleted on shutdown). Filters (all / fire / no fire / uploaded / run), search, ground-truth badges from the manifests, and tick boxes for batch runs.
2. **Stage** (`Stage.tsx`, `RunBar.tsx`): original video or live detector view with track boxes (red = relay, amber = pre-alarm, indigo = tracked), a timeline with ground truth, relay and pre-alarm markers, detector choice (YOLO11s / RT-DETR-L), switches for *Verify with VLM as events happen* and *Real-time pace*, and **Run detection** / **Stop**. After a run, a summary row shows relay time vs. smoke onset, event counts, VLM verdicts and Path A latency. **Results** (`Results.tsx`) scores a batch: fire clips caught, early relays, false alarms.
3. **Events** (`Events.tsx`): one card per alert with evidence crops. Relay alarms are pinned first and always shown as alarms (INV-5). Each card shows the VLM verdict and summary, or why it was not checked, and can send the event to the VLM. Pre-alarms have **Not a fire? Teach it…** (reason, author, approver), which calls `POST /api/feedback` → `hnm.add_false_alarm(...)` with the crop saved at event time. Relay alarms cannot be marked.

**Benchmarks tab** (`Benchmarks.tsx`): compares saved `data/logs/eval_metrics_cctv_*.json` results per detector and can start or stop a benchmark run (`eval/benchmark.py` in a subprocess, log streamed to the UI).

**Hard negatives tab** (`HardNegatives.tsx`): lists entries with camera, reason, author, approver, expiry and match counts, with a deactivate button. It also holds the editable **site context** (saved with author and version via `PUT /api/site-context`).

**Main API routes:** `GET /api/status`, `GET /api/clips`, `POST|DELETE /api/uploads`, `POST /api/try/run`, `POST /api/try/stop`, `GET /api/try/result`, `POST /api/try/verify`, `PUT /api/site-context`, `POST /api/feedback`, `GET /api/hnm`, `POST /api/hnm/{id}/deactivate`, `GET /api/benchmarks`, `POST /api/benchmarks/run|stop`.

---

## 8. Offline Evaluation Harness (`eval/benchmark.py`)

```bash
python eval/benchmark.py --manifest eval/manifest_cctv.csv [--detector yolo|rtdetr] [--weights PATH] \
    [--config FILE] [--calibrate] [--modes 1,2,3] [--no-vlm] [--tag NAME]
```

| Flag | Meaning |
|---|---|
| `--manifest` | CSV of clips (required). Rows whose video file is missing are skipped with a warning. |
| `--detector`, `--weights` | Override the Path A backend and/or its weights file. |
| `--config` | Use another YAML config (default: `$VISD_CONFIG` or `config.yaml`). |
| `--calibrate` | Fit Platt scaling (`sigmoid(a·logit(conf) + b)`) on the calibration split and apply it on the test split. |
| `--modes` | Ablation modes to report (default `1,2,3`). |
| `--no-vlm` | Run without Path B. |
| `--tag` | Suffix for output files, e.g. `cctv_det_rtdetr`. |

**Manifests:** `eval/manifest_cctv.csv` (main benchmark: fixed-camera Bilkent VisiFire clips with same-camera calibration/test pairs), `eval/manifest.csv` (web/stock clips, pipeline smoke test only), `eval/manifest.example.csv` (format).

**Manifest columns:**
* `video_path` (relative to the repo root), `site_id` (used as the camera id, so hard negatives are shared between clips of one camera), `split`;
* `label` (`1` = real fire/smoke, `0` = confounder/negative);
* `event_start_sec`: first time smoke or flame is visible to a human annotator; empty for negatives;
* `duration_sec`.

`split` takes one of these values (a clip in both splits is an error):
* `calibration`: used for confidence calibration and for populating hard-negative memory;
* `test`: held out. Must come from different days, and preferably different sites, than `calibration`.

**Protocol:**
* Hard-negative memory is populated **only** from `calibration` videos, via a scripted "operator", and is frozen during `test`. Marking and replaying the same clip is not a valid test of suppression (`scripts/hnm_check.py` tests suppression on a different segment of the same camera, plus real smoke composited at the same position).
* All metrics are reported on `test` only.

**Ablation modes:**
1. Raw detector: any detection ≥ `r1_high_conf_score` counts as an alarm (no tracking or gate).
2. Path A: tracker + physics gate + R1/R2 (relay alarms) and Path A operator notifications without HNM/VLM.
3. Full system: Path A relay alarms (identical to mode 2 by INV-1) **plus** operator notifications after HNM + VLM.

**Metrics (separate rows for relay alarms and operator notifications):**
* Event-level TP / FN on positives. TP means an alarm or notification at or after `event_start_sec - 2 s` (`TP_SLACK_SEC`).
* **Time to detection** (median, P90) = first alarm or notification time − `event_start_sec`.
* **False alarms per camera-hour** on negatives (and on positive clips before `event_start_sec`).
* Precision, recall, and nuisance-notification reduction (%) of mode 3 vs. mode 2.
* **Missed-hazard rate due to Path B / HNM:** test-positive events whose notification was suppressed or deprioritized. Reported explicitly, even if zero.
* Path A latency (mean, P95) and VLM latency (mean, P95, timeout rate).

**Outputs** (in `logs.dir`, with `_<tag>` suffix when `--tag` is set): `eval_results.csv` (per clip), `eval_summary.md` (the tables above), `eval_metrics.json` (read by the dashboard's Benchmarks tab). The summary warns when the test set has fewer than 20 positive events or 10 negative camera-hours: the numbers are anecdotal below that.

---

## 9. Agent / Developer Execution Checklist

* [ ] **Milestone 1 (Scaffolding & Contracts):** directory tree, `requirements.txt`, `config.yaml`, `schemas.py`, `config_loader.py` (with the validation in §4).
* [ ] **Milestone 2 (Path A):** `ingestion.py`, `path_a_detector.py`. `pytest tests/test_physics_gate.py tests/test_tracker.py` must cover:
  * a static box fails the gate;
  * a box with single-frame jitter fails the growth test;
  * lateral-moving smoke passes via `mean_flow_norm`;
  * R2 fires only after `r2_sustain_sec` of continuous qualification and resets on a gap;
  * one track emits at most one pre-alarm and one relay event.
* [ ] **Milestone 3 (Hard-Negative Memory):** `pytest tests/test_hard_negative_memory.py`:
  * an identical crop is suppressed;
  * an expired entry does not suppress;
  * a missing approver is rejected;
  * the cap is enforced;
  * marking a relay-alarm event is rejected.
* [ ] **Milestone 4 (Path B, Relay, Pipeline):** `pytest tests/test_safety_invariant.py tests/test_relay_mock.py` must prove:
  * R1/R2 candidates set `relay_fired=True` when the VLM returns `is_hazardous=False`, times out, raises, or returns invalid JSON (INV-1, INV-3);
  * `trigger_relay` is called **before** `vlm_worker.submit` (mock call ordering) (INV-2);
  * a pre-alarm candidate with VLM `is_hazardous=True` does **not** fire the relay (INV-1);
  * an HNM match on a relay candidate is impossible (HNM is not consulted on the relay branch);
  * the relay stays latched across later events until `reset()` (INV-4);
  * `trigger_relay` rejects records without `relay_rule`;
  * `path_b_vlm.py` and `hard_negative_memory.py` do not import `relay_mock` (static check).
* [ ] **Milestone 5 (UI & Benchmark):** run the benchmark on a manifest with separate `calibration` and `test` splits. Confirm that a nuisance pre-alarm marked from a calibration clip suppresses a **different** test clip from the same camera position, and that a real-smoke test clip at the same position is not suppressed. Report both.

---

## 10. Licensing Notes (read before any reuse beyond the POC)

| Component | Licence | Implication |
| --- | --- | --- |
| VISD27's own code | AGPL-3.0-only | Distributing it, or offering a modified version over a network, requires sharing the complete source under the same licence |
| Ultralytics YOLO11 (code and official weights) | AGPL-3.0 | Commercial or product use requires an Ultralytics Enterprise licence or a different detector (e.g., an in-house or permissively licensed model) |
| `leeyunjai/yolo11-firedetect` weights | Not stated; training data not stated | Demo only. No performance claims |
| D-Fire and other public datasets | Check each dataset's terms | Verify before training any model intended for product |
| Qwen3-VL / Qwen2.5-VL | Apache-2.0 | Permissive; keep the notice |
| OpenCLIP code / LAION-trained weights | MIT / check weight and dataset terms | Legal review before product use |
| FastAPI, React, Vite, FAISS, OpenCV, Pydantic | MIT / MIT / MIT / MIT / Apache-2.0 / MIT | Permissive |
