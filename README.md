<div align="center">

# VISD27

Video smoke and fire detection for a small box next to the camera.
A frozen object detector plus fixed rules raise the alarm. A local vision-language model (VLM) describes each event, and it has no way to touch the alarm.

[![License: AGPL-3.0](https://img.shields.io/badge/license-AGPL--3.0-4f46e5)](LICENSE)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-0f172a)
![Edge: NVIDIA Jetson](https://img.shields.io/badge/edge-NVIDIA%20Jetson-76b900)
![Offline](https://img.shields.io/badge/runs-100%25%20offline-15803d)
[![Contributions welcome](https://img.shields.io/badge/contributions-welcome-f59e0b)](CONTRIBUTING.md)

<img src="https://cdn.jsdelivr.net/gh/YeshwanthSadum/visd27@main/docs/assets/demo.gif" alt="VISD27 dashboard: RT-DETR-L detects smoke behind a fence, the relay fires 0.4 s after smoke appears, and the local VLM adds a plain-language verdict to each event" width="100%">

<sub>Dashboard recording at 4× speed. RT-DETR-L on a 320×240 CCTV clip fires the relay at 6.4 s, 0.4 s after smoke appears. Qwen3-VL 4B then checks each event on the same laptop and writes a short note. [Full video, MP4, 2:06](docs/assets/demo.mp4)</sub>

</div>

## What's inside

The poster shows how the pieces fit: the alarm path, the wall between it and the advisory parts, the hard-negative memory, the VLM's evidence and the benchmark results. Click it for the full-size image.

<a href="docs/poster/poster.png"><img src="https://cdn.jsdelivr.net/gh/YeshwanthSadum/visd27@d65486aa78314f588a4d5d3f4e0c479bf9268e14/docs/poster/poster.png" alt="VISD27 poster: architecture, alarm path, safety boundary, hard-negative memory, VLM annotation, results and edge deployment" width="100%"></a>

<sub>A0 landscape poster. Also as [PDF](docs/poster/poster.pdf) and [HTML](docs/poster/poster.html).</sub>

---

## Why VISD27

Cameras see smoke where ceiling detectors are slow or useless, in warehouses, atriums, tunnels, car parks and yards. Training a YOLO model on fire photos gets you a demo. It doesn't get you a detector you'd wire to a fire panel.

A detector you'd trust has to do four things. It has to make the same alarm decision every time for the same video, so someone can audit it. It has to ignore steam, headlights and reflections without missing real smoke. It has to tell the operator what it saw, fast. And it has to run next to the camera with no cloud.

Most open-source projects I found do one or two of these. VISD27 does all four in one pipeline you can read, test and run on a laptop today. The target is an NVIDIA Jetson, and getting there is still open work ([#1](../../issues/1), [#2](../../issues/2)).

The design choice that matters most is which models may decide the alarm. The alarm path uses a learned detector, so it is still a statistical model that can miss a fire or flag a lamp. But its weights are frozen, its output is a box and a score, and everything after it is a hand-written rule you can read and unit-test. The same video with the same weights and config gives the same decision. A generative VLM is different. Its output is free text that changes with the prompt, the model version and the site notes, and it can hallucinate. So VISD27 lets the VLM describe events and keeps it away from the relay.

### What's different

**The relay is out of the VLM's reach.** Only Path A can fire it. That is the detector, then the tracker, then the motion gate, then rules R1/R2. The VLM and the hard-negative memory don't hold a reference to the relay object, and a test parses their imports to keep it that way. Five safety invariants (INV-1 to INV-5) are checked in `tests/`.

**One bright frame can't raise an alarm.** The tracker scores each object over a 3 s window. A gate of hand-tuned motion heuristics then checks that the box grows or that optical flow inside it is large enough. The code calls it the "physics gate", but it is a heuristic, not a physical model. It counts movement in any direction, so smoke pushed sideways by wind still passes.

**Operators can label nuisances, with a second signature.** Mark a steam vent as "not a fire" and similar pre-alarms on that camera stop pinging anyone. Nothing is retrained. VISD27 stores an OpenCLIP embedding of the crop and later does a nearest-neighbour lookup (cosine similarity plus box overlap) against these labelled false positives. Each entry needs an author and an approver, expires after 30 days, and each camera holds at most 50. It mutes notifications only. A relay alarm can't be marked.

**A local VLM writes the operator's note, as a second opinion.** Qwen3-VL 4B (via Ollama) gets full-resolution crops from 2 s before, 1 s before and the moment of the event, plus the whole frame. It also reads plain-English site notes such as "white steam from the boiler pipe is normal". The operator sees "dark smoke rising near the panel, growing" instead of a bare box. Its verdict is advisory and can be wrong. It runs in a background queue of 4 that drops the oldest request, so a slow or crashed VLM can't delay anything.

**The benchmark counts alarms, not boxes.** `eval/benchmark.py` reports time from smoke onset to alarm, false alarms per camera-hour, and how many real events the advisory parts hid. Tuning and test clips are kept separate. mAP alone can't tell you any of that.

**Everything runs on one box.** The detector samples 3 frames per second. You can swap YOLO11s for RT-DETR-L with one flag. Nothing calls the cloud, so video stays on site.

### How it compares

| | VISD27 | Fire/smoke YOLO demos | Frigate NVR + GenAI | NVIDIA VSS blueprint |
|---|:-:|:-:|:-:|:-:|
| Alarm decided by a frozen detector + fixed, testable rules, with no generative model in the loop | ✅ | ❌ single score threshold | ❌ | ❌ |
| Temporal tracking + motion/growth heuristics for smoke | ✅ | ❌ | partial (motion) | partial (tracker) |
| VLM description, kept out of the alarm path | ✅ | ❌ | ✅ (no alarm path) | ❌ (VLM filters alerts) |
| Nuisance suppression by embedding retrieval, with approval + expiry | ✅ | ❌ | ❌ | ❌ |
| Event-level benchmark (TTD, FA/camera-hour) | ✅ | ❌ | ❌ | ❌ |
| Runs fully offline on one edge device | ✅ | ✅ | ✅ | needs a large GPU |
| Built for fire/smoke | ✅ | ✅ | ❌ general NVR | ❌ general video |

> VISD27 is **not an approved fire detector**. It samples compressed video at 3 FPS, so it can't see flame flicker ([#6](../../issues/6)), and it has no thermal input. The numbers below show the method works on a small test set. They aren't certification evidence.

---

## How it works

```mermaid
flowchart LR
    CAM["IP camera<br/>RTSP / file"] --> ING["Ingestion<br/>3 FPS sampler<br/>+ ring buffer"]
    ING --> DET

    subgraph A["Path A: alarm path (frozen detector + fixed rules)"]
        DET["Detector<br/>YOLO11s or RT-DETR-L"] --> TRK["IoU tracker<br/>track score"]
        TRK --> PHY["Motion gate (heuristic)<br/>growth · flow · upward flow"]
        PHY --> RULES{"R1 high conf<br/>R2 sustained"}
    end

    RULES -- fire --> RELAY[["Latching relay<br/>→ fire panel"]]
    RULES -- pre-alarm / alarm event --> HNM

    subgraph ADV["Advisory (can never touch the relay)"]
        HNM["Hard-negative memory<br/>OpenCLIP embeddings + FAISS k-NN<br/>approver · TTL · cap"] --> VLM["Path B: local VLM<br/>Qwen3-VL 4B via Ollama"]
    end

    VLM --> UI["Operator dashboard<br/>React + FastAPI"]
    RELAY --> UI

    style RELAY fill:#fef2f2,stroke:#dc2626,color:#7f1d1d
    style A fill:#eef2ff,stroke:#4f46e5
    style ADV fill:#f8fafc,stroke:#94a3b8,stroke-dasharray: 5 5
```

Path A runs on every sampled frame. A track has to show up in at least 5 of the last ~9 frames and pass the motion gate. Then one of two rules fires the relay. The track score is the mean of the track's top 3 detector confidences in the window. These confidences are uncalibrated model scores, not probabilities. R1 fires when the track score reaches 0.80. R2 fires when the score stays at or above 0.40 for 20 seconds straight. The pipeline triggers the relay before it queues any advisory work. Once on, the relay stays on until an operator resets it. There is no cooldown.

The advisory steps run after that. Hard-negative memory can mute a repeat notification when a pre-alarm matches an approved nuisance in the same place. The VLM reads the evidence crops and writes a short advisory verdict, for example "smoke, hazardous, 0.83, confirm and keep the alarm active". If it times out or returns garbage, the event stays `unverified` and nothing else changes.

### Safety invariants

| ID | Invariant | Enforced by |
|---|---|---|
| INV-1 | Only Path A rules R1/R2 set `relay_fired`. VLM and HNM cannot set, clear or delay it. | The relay object is not reachable from `path_b_vlm.py` or `hard_negative_memory.py` (checked by import/AST tests) |
| INV-2 | The relay fires *before* any advisory work is queued for that event. | `pipeline.py` ordering, `test_safety_invariant.py` |
| INV-3 | A VLM timeout, exception or invalid output never changes relay state. | `vlm_worker.py`, tests with failing verifiers |
| INV-4 | The relay latches until an explicit `reset()`. No cooldown. | `relay_mock.py`, `test_relay_mock.py` |
| INV-5 | Every relay alarm is shown as an alarm in the UI, whatever the VLM says. | Relay alarms pinned first in the event list (`test_relay_alarms_pinned_first`) |

## Results

These numbers come from the test split of `eval/manifest_cctv.csv`, fixed-camera clips from [Bilkent VisiFire](http://signal.ee.bilkent.edu.tr/VisiFire/Demo/SampleClips.html) with 9 fire or smoke events. Only Path A ran, on a laptop with a 6 GB NVIDIA GPU.

| Detector | Relay recall | Relay precision | False relays | Time to relay (median) | Path A latency / frame |
|---|---|---|---|---|---|
| RT-DETR-L | 0.67 (6/9) | 0.86 | 1 | 0.73 s | 125 ms (mean) |
| YOLO11s | 0.11 (1/9) | 1.00 | 0 | 96.7 s | 19.5 ms (mean) |

RT-DETR-L caught two thirds of the events with one false relay. YOLO11s is six times faster but missed almost everything on these grainy 320×240 clips. Neither result is good enough yet. Both detectors use community weights trained on internet fire photos, and better CCTV training data ([#4](../../issues/4)) is the obvious next step.

In both runs the advisory parts hid 0 real events, which is what INV-1 promises. Nine events is a tiny test set, so treat these as a sanity check, not a performance claim ([#5](../../issues/5)). Full tables are in [`eval_summary_cctv_det_rtdetr.md`](data/logs/eval_summary_cctv_det_rtdetr.md) and [`eval_summary_cctv_det_yolo.md`](data/logs/eval_summary_cctv_det_yolo.md).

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

The target device is an NVIDIA Jetson Orin Nano or Orin NX on JetPack 6, wired to an IP camera such as a Bosch AVIOTEC 8000i IR or any ONVIF/RTSP camera. Today the pipeline runs on a laptop. Nobody has built the Jetson TensorRT engines, container or memory budget yet. See [Help wanted](#help-wanted).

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

On Windows, `scripts\start_dashboard.bat` starts the server and opens the browser. It uses `.venv` if it exists, or the Python in `%VISD_PYTHON%`.

On Linux and Jetson, `./scripts/start_dashboard.sh` does the same and passes any arguments to the server, for example `./scripts/start_dashboard.sh --detector rtdetr --port 8080`. It uses `.venv` if it exists, or `$VISD_PYTHON`, or `python3`. Press `Ctrl+C` to stop the server. Without a screen (for example over SSH), it prints the address and does not open a browser.

What to try in the **Try** tab:

1. **Run one clip.** Pick `sBehindtheFence.avi`, choose **RT-DETR-L** and press **Run detection** (or `Enter`). Relay alarms (red) and pre-alarms (amber) appear on the timeline and in **Events**. Smoke starts at 6.0 s.
2. **Compare detectors.** Run the same clip with **YOLO11s**. It is faster, and on these low-resolution clips it usually fires much later or not at all.
3. **Get the VLM's second opinion.** Press **Verify N events with VLM** after a run (~15 s per event), or switch on **Verify with VLM as events happen**. The verdicts are advisory and can be wrong.
4. **Batch.** Tick several clips and press **Detect N clips**, then open **Results** for the scoreboard.
5. **Your own videos.** Drag videos or a folder onto the page. The sub-folder name becomes the camera id. Uploads are deleted when the server stops.
6. **Label a false alarm.** On a pre-alarm that is not a fire, click **Not a fire? Teach it…** and enter a reason, an author and an approver. VISD27 stores the crop's embedding, and similar pre-alarms on that camera stop notifying. No model is retrained. Relay alarms cannot be marked. Review the entries in **Hard negatives**.
7. **Benchmarks.** Compare the saved YOLO and RT-DETR results, or start a new run.

The server runs one GPU job at a time. A detection run, a VLM pass and a benchmark each wait for the other to finish.

### Headless / scripting

```bash
python scripts/smoke_run.py data/cctv/visifire/sBtFence2.avi --detector rtdetr --no-vlm   # prints alerts
python scripts/smoke_run.py rtsp://camera.local:554/stream1                                # any OpenCV source, incl. RTSP
python eval/benchmark.py --manifest eval/manifest_cctv.csv --detector rtdetr --no-vlm      # event-level benchmark
python eval/benchmark.py --manifest eval/manifest_cctv.csv --calibrate                      # Platt-scale scores on the calibration split
python scripts/hnm_check.py <nuisance_clip> <real_smoke_clip>                               # does HNM mute the nuisance but not real smoke?
```

### Configuration

[docs/configuration.md](docs/configuration.md) lists every key with its default and valid range, and says which way to move it. It also has recipes for missed fires, false relays, noisy notifications and slow edge devices.

All settings live in [`config.yaml`](config.yaml). That covers the sampling rate, the detector and its weights, tracker and physics-gate thresholds, the R1/R2 rules, hard-negative limits, the VLM model and timeout, and the site notes the VLM reads. The two detectors score confidence differently. When you switch detectors, re-check the R1, R2 and pre-alarm thresholds. Running the benchmark with `--calibrate` helps.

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
│   ├── start_dashboard.bat     # Windows launcher
│   └── start_dashboard.sh      # Linux / Jetson launcher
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

Each item has an issue with background and step-by-step tasks.

- [#1](../../issues/1) Test the Jetson setup on a laptop with a fake RTSP camera, TensorRT and a memory limit.
- [#2](../../issues/2) Run VISD27 on a real Jetson Orin and report speed and memory.
- [#3](../../issues/3) Fix the missed alarm on `fire_1838133792.mp4`, where big smoke fails the gate and flame tracks keep splitting.
- [#4](../../issues/4) Train a detector on real CCTV footage and publish it with a licence.
- [#5](../../issues/5) Add labelled test videos. No coding needed, and it's a good first contribution.
- [#6](../../issues/6) Detect flame flicker to cut false alarms from lamps and headlights.
- [#7](../../issues/7) Connect a physical relay, a fault output and VMS events.
- [#8](../../issues/8) Write a one-command start script for Linux and Jetson. Also a good first contribution.

## Contributing

Code, data, benchmarks, docs and hardware reports are all welcome. Read [CONTRIBUTING.md](CONTRIBUTING.md) first. One rule isn't negotiable: nothing advisory may ever reach the relay. A PR that touches `pipeline.py`, `path_a_detector.py` or `relay_mock.py` has to keep `tests/test_safety_invariant.py` passing and explain why the change is safe.

## Licensing

Copyright (c) 2026 VISD27 contributors. VISD27's own code is licensed under the GNU Affero General Public License, version 3 only (`AGPL-3.0-only`), see [LICENSE](LICENSE). If you distribute VISD27, or let people use a modified version over a network, you must offer them the complete source under the same licence.

> Ultralytics is also AGPL-3.0. The default detectors, YOLO11s and RT-DETR-L, run through the `ultralytics` package. An Ultralytics Enterprise licence covers only Ultralytics' code, not VISD27's, and swapping the detector in `src/path_a_detector.py` doesn't change VISD27's own licence.

Models and data have their own terms. Check them before using anything beyond local testing:

| Asset | Source | Notes |
|---|---|---|
| Ultralytics YOLO / RT-DETR code | [ultralytics](https://github.com/ultralytics/ultralytics) | AGPL-3.0. Commercial use needs an Ultralytics licence or another detector |
| `firedetect-11s.pt` | [leeyunjai/yolo11-firedetect](https://huggingface.co/leeyunjai/yolo11-firedetect) | No stated licence or training data. Demo only |
| `fire_rtdetr.pt` | [seawsurf/fire_rtdetr](https://huggingface.co/seawsurf/fire_rtdetr) | RT-DETR-L trained on FASDD_CV. Demo only |
| Qwen3-VL 4B | [Ollama library](https://ollama.com/library/qwen3-vl) | See the model's licence |
| OpenCLIP ViT-B-32 (LAION-2B) | [open_clip](https://github.com/mlfoundations/open_clip) | MIT (code). See the weights' terms |
| CCTV test clips | [Bilkent VisiFire](http://signal.ee.bilkent.edu.tr/VisiFire/Demo/SampleClips.html) | Research samples (Töreyin et al.). Ask the authors before other use |
| Web test clips | [zwanderer/smolvlm2-fire-videos](https://huggingface.co/datasets/zwanderer/smolvlm2-fire-videos) | Pipeline smoke test only |

> VISD27 is not a certified fire detector. Don't use it in place of an approved fire alarm system.
