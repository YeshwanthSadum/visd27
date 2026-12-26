<div align="center">

# VISD27

**An open framework for building video smoke and fire detection (VISD) that runs on the edge.**
A deterministic detector controls the alarm. A local vision-language model explains it. The model is never in the alarm loop.

[![License: MIT](https://img.shields.io/badge/license-MIT-4f46e5)](LICENSE)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-0f172a)
![Edge: NVIDIA Jetson](https://img.shields.io/badge/edge-NVIDIA%20Jetson-76b900)
![Offline](https://img.shields.io/badge/runs-100%25%20offline-15803d)
[![Contributions welcome](https://img.shields.io/badge/contributions-welcome-f59e0b)](CONTRIBUTING.md)

<img src="docs/assets/demo.gif" alt="VISD27 dashboard: RT-DETR-L detects smoke behind a fence, the relay fires 0.4 s after smoke appears, and the local VLM adds a plain-language verdict to each event" width="100%">

<sub>Recorded from the dashboard (4× speed). RT-DETR-L on a 320×240 CCTV clip: the relay fires at 6.4 s, 0.4 s after smoke appears. Qwen3-VL 4B then verifies each event locally and writes an advisory note. [Full-length video (MP4, 2:26)](docs/assets/demo.mp4)</sub>

</div>

---

## Why VISD27

Video smoke detection is useful wherever point detectors are slow or don't work: warehouses, atriums, tunnels, car parks, outdoor yards. Building one is harder than training a fire/smoke YOLO model. A real system must:

1. **Decide the alarm predictably.** Same input, same output, explainable to an auditor.
2. **Stay quiet around steam, headlights, dust and reflections** without missing real smoke.
3. **Tell the operator what it sees**, quickly, so they can act.
4. **Run on a small box next to the camera** with no cloud dependency.

Open-source projects usually solve one of these. VISD27 tries to solve all four in one pipeline you can read, test and run on a laptop today, and is built to move onto an NVIDIA Jetson.

### Key differentiators

| | What VISD27 does | Why it matters |
|---|---|---|
| **Safety boundary in code** | Only Path A (detector → tracker → physics gate → rules R1/R2) can fire the relay. The VLM and the hard-negative memory have no reference to the relay object. Five safety invariants (INV-1 to INV-5) are enforced structurally and covered by tests. | You get generative-AI explanations without giving a probabilistic model control of a fire alarm. |
| **Temporal + physics gating, not single-frame scores** | An IoU tracker scores each track over a 3 s window. A direction-agnostic physics gate (area growth, normalized optical flow, upward flow) must pass before any rule can fire. | One bright frame does not trigger an alarm. Smoke has to behave like smoke. |
| **Governed false-alarm learning** | Operators teach nuisances (steam vent, headlights) into an OpenCLIP + FAISS memory. Every entry needs an author and an approver, expires after a TTL and is capped per camera. It can suppress repeat *notifications* only, never the relay. | The site gets quieter over time while the alarm path stays frozen and auditable. |
| **Local VLM verification** | Qwen3-VL 4B via Ollama checks full-resolution crops at T-2 s, T-1 s and T0 plus a context frame, and adds site context ("white steam from the boiler pipe is normal"). It runs in a bounded, drop-oldest worker. | Operators get "dark smoke rising near the panel, growing" instead of a bare bounding box. A VLM timeout cannot delay the alarm. |
| **Benchmarks that measure what matters** | Event-level metrics with calibration/test splits: time-to-detection, false alarms per camera-hour and missed hazards caused by the advisory path, not just mAP. | You can see whether a change makes the system faster or quieter, and whether it ever hid a real fire. |
| **Edge-first and fully open** | 3 FPS sampling, pluggable detectors (YOLO11s or RT-DETR-L), local VLM, no cloud calls. Runs on a laptop GPU today. Jetson Orin is the target. | Data stays on site. Bandwidth and latency stay low. |

### How it compares

| | VISD27 | Fire/smoke YOLO demos | Frigate NVR + GenAI | NVIDIA VSS blueprint |
|---|:-:|:-:|:-:|:-:|
| Deterministic alarm rules, separate from AI | ✅ | ❌ score threshold | ❌ | ❌ |
| Temporal tracking + physics gate for smoke | ✅ | ❌ | partial (motion) | partial (tracker) |
| VLM explanation, kept out of the alarm path | ✅ | ❌ | ✅ (no alarm path) | ✅ (VLM verifies alerts) |
| Learned nuisance suppression with approval + TTL | ✅ | ❌ | ❌ | ❌ |
| Event-level benchmark (TTD, FA/camera-hour) | ✅ | ❌ | ❌ | ❌ |
| Runs fully offline on one edge device | ✅ | ✅ | ✅ | needs a large GPU |
| Built for fire/smoke | ✅ | ✅ | ❌ general NVR | ❌ general video |

> **Honest scope.** VISD27 is a research and engineering framework, **not an approved fire detector**. It samples compressed video at 3 FPS and has no ≥25 FPS flame-flicker front end or thermal fusion. Treat all results as engineering evidence, not approval evidence.

---

## How it works

```mermaid
flowchart LR
    CAM["IP camera<br/>RTSP / file"] --> ING["Ingestion<br/>3 FPS sampler<br/>+ ring buffer"]
    ING --> DET

    subgraph A["Path A: safety function (deterministic)"]
        DET["Detector<br/>YOLO11s or RT-DETR-L"] --> TRK["IoU tracker<br/>track score"]
        TRK --> PHY["Physics gate<br/>growth · flow · upward flow"]
        PHY --> RULES{"R1 high conf<br/>R2 sustained"}
    end

    RULES -- fire --> RELAY[["Latching relay<br/>→ fire panel"]]
    RULES -- pre-alarm / alarm event --> HNM

    subgraph ADV["Advisory (can never touch the relay)"]
        HNM["Hard-negative memory<br/>OpenCLIP + FAISS<br/>approver · TTL · cap"] --> VLM["Path B: local VLM<br/>Qwen3-VL 4B via Ollama"]
    end

    VLM --> UI["Operator dashboard<br/>React + FastAPI"]
    RELAY --> UI

    style RELAY fill:#fef2f2,stroke:#dc2626,color:#7f1d1d
    style A fill:#eef2ff,stroke:#4f46e5
    style ADV fill:#f8fafc,stroke:#94a3b8,stroke-dasharray: 5 5
```

**Path A** runs on every sampled frame. A track becomes an alarm only if it persists (≥5 of ~9 frames in 3 s), passes the physics gate, and then meets either **R1** (track score ≥ 0.80) or **R2** (score ≥ 0.40 held for 20 s). The relay is triggered *before* any advisory work is queued, and it latches until it is reset explicitly. There is no cooldown on the relay.

**Advisory work** comes after the relay. Hard-negative memory can mute a repeat *notification* for a pre-alarm that matches an approved nuisance at the same place. The VLM gets the evidence crops and writes a short verdict ("smoke, hazardous · 0.83 · confirm and keep the alarm active"). If the VLM times out or returns garbage, the event is marked `unverified` and nothing else changes.

### Safety invariants

| ID | Invariant | Enforced by |
|---|---|---|
| INV-1 | Only Path A rules R1/R2 set `relay_fired`. VLM and HNM cannot set, clear or delay it. | The relay object is not reachable from `path_b_vlm.py` or `hard_negative_memory.py` (checked by import/AST tests) |
| INV-2 | The relay fires *before* any advisory work is queued for that event. | `pipeline.py` ordering, `test_safety_invariant.py` |
| INV-3 | A VLM timeout, exception or invalid output never changes relay state. | `vlm_worker.py`, tests with failing verifiers |
| INV-4 | The relay latches until an explicit `reset()`. No cooldown. | `relay_mock.py`, `test_relay_mock.py` |
| INV-5 | Every relay alarm is shown as an alarm in the UI, whatever the VLM says. | Relay alarms pinned first in the event list (`test_relay_alarms_pinned_first`) |

## Results

Benchmark on fixed-camera CCTV clips from [Bilkent VisiFire](http://signal.ee.bilkent.edu.tr/VisiFire/Demo/SampleClips.html) (`eval/manifest_cctv.csv`, test split, 9 positive events). Path A only, laptop with a 6 GB NVIDIA GPU:

| Detector | Relay recall | Relay precision | False relays | Time to relay (median) | Path A latency / frame |
|---|---|---|---|---|---|
| RT-DETR-L | 0.67 (6/9) | 0.86 | 1 | 0.73 s | 125 ms (mean) |
| YOLO11s | 0.11 (1/9) | 1.00 | 0 | 96.7 s | 19.5 ms (mean) |

In both runs the advisory path caused **0 missed hazards**, which is what INV-1 requires. The test set is small (9 positives, under 0.1 negative camera-hours), so read these numbers as a smoke test of the method, not as performance claims. The full tables are in [`data/logs/eval_summary_cctv_det_rtdetr.md`](data/logs/eval_summary_cctv_det_rtdetr.md) and [`…_yolo.md`](data/logs/eval_summary_cctv_det_yolo.md). Both detectors use community weights trained on generic fire images, so the first thing to improve is CCTV-specific training data. See [Contributing](#contributing).

<p align="center"><a href="docs/poster/poster.png"><img src="docs/poster/poster.png" alt="VISD27 poster" width="60%"></a><br/><sub>Project poster (<a href="docs/poster/poster.pdf">PDF</a>)</sub></p>

---

## Requirements

| | Minimum | Tested with |
|---|---|---|
| OS | Linux or Windows 10/11 (macOS: CPU only) | Windows 11 |
| Python | 3.10+ | 3.11 |
| GPU | Optional. NVIDIA with CUDA 12 for real-time RT-DETR-L and the VLM | Laptop RTX GPU, 6 GB VRAM |
| Node.js | 20+ (only to build the dashboard) | 22 |
| [Ollama](https://ollama.com) | Recent release with Qwen3-VL support (only for the VLM) | |
| Disk | ~8 GB (PyTorch, weights, VLM, sample clips) | |

Edge target: **NVIDIA Jetson Orin Nano / Orin NX** (JetPack 6) next to an IP camera, e.g. a Bosch AVIOTEC 8000i IR or any ONVIF/RTSP camera. The pipeline runs on the laptop today. Jetson packaging (TensorRT engines, container, memory budget) is open work. See [Help wanted](#help-wanted).

## Installation

```bash
git clone https://github.com/YeshwanthSadum/visd27.git
cd visd27

# 1. Python environment
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124   # pick the wheel for your CUDA, or CPU
pip install -r requirements.txt

# 2. Model weights and test clips (not stored in git)
python scripts/download_assets.py      # or: --only models / --only cctv / --only web

# 3. Local VLM (optional, for Path B)
ollama pull qwen3-vl:4b-instruct

# 4. Dashboard
cd dashboard && npm ci && npm run build && cd ..

# 5. Check that everything works
python -m pytest -q
```

Behind an HTTP proxy, export `https_proxy` before steps 1–4, and set `no_proxy=localhost,127.0.0.1` so the dashboard and Ollama calls stay local.

## Usage

### Dashboard

```bash
python ui/server.py                        # YOLO11s, VLM on → http://127.0.0.1:8000
python ui/server.py --detector rtdetr      # RT-DETR-L (catches more, slower)
python ui/server.py --no-vlm               # Path A + hard-negative memory only
python ui/server.py --config configs/site.yaml   # per-site config (or set VISD_CONFIG)
```

On Windows, `scripts\start_dashboard.bat` starts the server (using `.venv` if present, or `%VISD_PYTHON%`) and opens the browser.

What to try in the **Try** tab:

1. **Run one clip.** Pick `sBehindtheFence.avi`, choose **RT-DETR-L** and press **Run detection** (or `Enter`). Relay alarms (red) and pre-alarms (amber) appear on the timeline and in **Events**. Smoke starts at 6.0 s.
2. **Compare detectors.** Run the same clip with **YOLO11s**. It is faster and usually fires much later on these low-resolution clips.
3. **Verify with the VLM.** Press **Verify N events with VLM** after a run (~15 s per event), or switch on **Verify with VLM as events happen**. Verdicts are advisory.
4. **Batch.** Tick several clips and press **Detect N clips**, then open **Results** for the scoreboard.
5. **Your own videos.** Drag videos or a folder onto the page. The sub-folder name becomes the camera id. Uploads are deleted when the server stops.
6. **Teach a false alarm.** On a pre-alarm that is not a fire, click **Not a fire? Teach it…** and enter a reason, an author and an approver. Similar pre-alarms on that camera stop notifying. Relay alarms cannot be marked. Review the entries in **Hard negatives**.
7. **Benchmarks.** Compare the saved YOLO and RT-DETR results, or start a new run.

Only one GPU job runs at a time (a detection run, a VLM pass or a benchmark).

### Headless / scripting

```bash
python scripts/smoke_run.py data/cctv/visifire/sBtFence2.avi --detector rtdetr --no-vlm   # prints alerts
python scripts/smoke_run.py rtsp://camera.local:554/stream1                                # any OpenCV source, incl. RTSP
python eval/benchmark.py --manifest eval/manifest_cctv.csv --detector rtdetr --no-vlm      # event-level benchmark
python eval/benchmark.py --manifest eval/manifest_cctv.csv --calibrate                      # Platt-scale scores on the calibration split
python scripts/hnm_check.py <nuisance_clip> <real_smoke_clip>                               # does HNM mute the nuisance but not real smoke?
```

### Configuration

**Full parameter reference and tuning guide: [docs/configuration.md](docs/configuration.md).** Every key, its default, its valid range, which way to move it, and recipes for common problems (missed fires, false relays, noisy notifications, slow edge devices).

Everything is in [`config.yaml`](config.yaml): sampling rate, detector backend and weights, tracker and physics-gate thresholds, R1/R2 rule parameters, hard-negative governance (TTL, cap, approver), VLM model, timeout and **site context** lines that are passed to the VLM. Confidence scales differ between detectors, so re-check the R1/R2/pre-alarm thresholds (the benchmark with `--calibrate` helps) when you switch detectors.

---

## Repository structure

```
visd27/
├── config.yaml                 # all thresholds, rules, governance and model settings
├── src/
│   ├── schemas.py              # Pydantic data contracts
│   ├── config_loader.py        # YAML config + threshold validation
│   ├── ingestion.py            # timestamp-based 3 FPS sampler + ring buffer (files or RTSP)
│   ├── path_a_detector.py      # detector, IoU tracker, physics gate, rules R1/R2, debounce
│   ├── relay_mock.py           # latching relay (stand-in for a hardware output)
│   ├── hard_negative_memory.py # governed OpenCLIP + FAISS nuisance memory
│   ├── path_b_vlm.py           # evidence builder + Ollama VLM verifier (no relay import)
│   ├── vlm_worker.py           # bounded drop-oldest queue, one request per track
│   └── pipeline.py             # orchestrator: relay first, advisory work after
├── ui/
│   ├── server.py               # FastAPI backend, serves the built dashboard
│   ├── try_runs.py             # run queue for the Try tab
│   └── media.py                # previews, thumbnails, H.264 transcoding
├── dashboard/                  # React + Vite operator dashboard (TypeScript)
├── eval/
│   ├── benchmark.py            # event-level benchmark (TTD, FA/camera-hour, missed hazards)
│   └── manifest_*.csv          # clip lists with ground truth and calibration/test split
├── scripts/
│   ├── download_assets.py      # fetch weights and test clips
│   ├── smoke_run.py            # headless run on a file or stream
│   ├── hnm_check.py            # hard-negative memory acceptance check
│   └── start_dashboard.bat     # Windows launcher
├── tests/                      # unit + safety-invariant tests (pytest)
├── data/                       # clips, logs, hard negatives (mostly git-ignored)
├── models/                     # detector weights (git-ignored)
└── docs/
    ├── configuration.md        # every parameter + tuning guide
    ├── implementation-spec.md  # full engineering spec of the pipeline
    ├── research-survey.md      # literature on hybrid detector + VLM smoke detection
    ├── poster/                 # project poster (HTML, PNG, PDF)
    └── assets/                 # demo video and screenshots
```

## Help wanted

These are good places to start. Each has an issue with more detail:

- **Simulate the Jetson pipeline on a laptop.** RTSP via MediaMTX, TensorRT FP16 RT-DETR-L, and a memory-capped Docker container that mimics a 4 GB Orin Nano.
- **Run on a real Jetson Orin.** JetPack container, TensorRT engines, measured latency and memory.
- **CCTV training data.** Fine-tune the detector on fixed-camera smoke, synthetic smoke on real backgrounds, and hard negatives.
- **Bigger benchmark.** More labelled CCTV clips and negative camera-hours, so the numbers mean something.
- **Flame-flicker front end** (≥25 FPS) and optional thermal fusion.
- **Hardware relay / ONVIF / VMS outputs** that replace `relay_mock.py`.

## Contributing

Contributions are welcome: code, data, benchmarks, docs and hardware reports. Read [CONTRIBUTING.md](CONTRIBUTING.md) first. The one rule that is not up for negotiation: **nothing advisory may ever reach the relay.** PRs that touch `pipeline.py`, `path_a_detector.py` or `relay_mock.py` must keep `tests/test_safety_invariant.py` green and explain why the change is safe.

## Licensing

VISD27's own code is released under the **MIT licence** (see [LICENSE](LICENSE)).

> **Ultralytics is AGPL-3.0.** The default detectors (YOLO11s, RT-DETR-L) run through the `ultralytics` package. If you distribute or offer a network service that includes Ultralytics, the AGPL applies to that combination, unless you hold an Ultralytics Enterprise licence. For a fully permissive stack, swap in a detector under a permissive licence (the backend is pluggable in `src/path_a_detector.py`).

Third-party models and data have their own terms. Check them before using anything beyond local testing:

| Asset | Source | Notes |
|---|---|---|
| Ultralytics YOLO / RT-DETR code | [ultralytics](https://github.com/ultralytics/ultralytics) | AGPL-3.0. Commercial use needs an Ultralytics licence or another detector |
| `firedetect-11s.pt` | [leeyunjai/yolo11-firedetect](https://huggingface.co/leeyunjai/yolo11-firedetect) | No stated licence or training data. Demo only |
| `fire_rtdetr.pt` | [seawsurf/fire_rtdetr](https://huggingface.co/seawsurf/fire_rtdetr) | RT-DETR-L trained on FASDD_CV. Demo only |
| Qwen3-VL 4B | [Ollama library](https://ollama.com/library/qwen3-vl) | See the model's licence |
| OpenCLIP ViT-B-32 (LAION-2B) | [open_clip](https://github.com/mlfoundations/open_clip) | MIT (code). See the weights' terms |
| CCTV test clips | [Bilkent VisiFire](http://signal.ee.bilkent.edu.tr/VisiFire/Demo/SampleClips.html) | Research samples (Töreyin et al.). Ask the authors before other use |
| Web test clips | [zwanderer/smolvlm2-fire-videos](https://huggingface.co/datasets/zwanderer/smolvlm2-fire-videos) | Pipeline smoke test only |

> VISD27 is not a certified fire detection product and must not replace an approved fire alarm system.
