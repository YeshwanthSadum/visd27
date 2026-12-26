# Configuration and tuning guide

Every behaviour of VISD27 is controlled from one YAML file, [`config.yaml`](../config.yaml). This guide lists every parameter: what it does, its default, the allowed values, and which way to move it for your site.

- [How to change parameters](#how-to-change-parameters)
- [Parameter reference](#parameter-reference)
  - [Top level](#top-level) · [`ingestion`](#ingestion) · [`path_a`](#path_a--detector-tracker-physics-gate) · [`path_a.relay_rules`](#path_arelay_rules--alarm-rules) · [`hard_negative_memory`](#hard_negative_memory) · [`path_b_vlm`](#path_b_vlm) · [`notifications`](#notifications) · [`relay_mock`, `logs`](#relay_mock-and-logs)
- [Validation rules](#validation-rules)
- [Tuning recipes](#tuning-recipes)
- [A safe tuning workflow](#a-safe-tuning-workflow)

---

## How to change parameters

| Method | Scope | Example |
|---|---|---|
| Edit `config.yaml` | Default for every tool | `r1_high_conf_score: 0.75` |
| `--config <file>` | One process (server, `smoke_run.py`, `benchmark.py`) | `python ui/server.py --config configs/warehouse.yaml` |
| `VISD_CONFIG=<file>` env var | Every process started from this shell, including benchmarks the dashboard launches | `VISD_CONFIG=configs/tunnel.yaml python ui/server.py` |
| `--detector yolo\|rtdetr` | Overrides `path_a.detector` only | `python ui/server.py --detector rtdetr` |
| `--no-vlm`, `--no-hnm` | Switch off Path B or the hard-negative memory | `python scripts/smoke_run.py clip.mp4 --no-vlm` |
| Dashboard | Hard-negative entries (label / deactivate). Site context through `PUT /api/site-context` | See README > Usage |

Priority: `--config` > `VISD_CONFIG` > `config.yaml`. Keys you leave out fall back to the defaults below, so a per-site file only needs the values that differ:

```yaml
# configs/loading-dock.yaml: only what differs from the defaults
camera_id: "dock-east"
path_a:
  detector: "rtdetr"
  relay_rules:
    r2_sustain_sec: 15.0
path_b_vlm:
  site_context:
    - "Diesel trucks idle at the dock doors; grey exhaust near the doors is normal."
```

> Note: a per-site file *replaces* `config.yaml`. It does not merge with it. Unset keys take the **code defaults** listed in this guide, which match the shipped `config.yaml` except for `path_b_vlm.site_context` (empty by default).

The config is loaded and validated at start-up (see [Validation rules](#validation-rules)). **Restart the server after changing it.** An invalid combination stops start-up with a clear error instead of running with bad thresholds.

---

## Parameter reference

### Top level

| Key | Default | Type | What it does |
|---|---|---|---|
| `camera_id` | `"cam01"` | string | Camera id written on every event and used to scope hard-negative entries. The dashboard overrides it per clip (sub-folder name of uploads, or `site_id` from the manifest), so clips of the same physical camera share their hard negatives. |

### `ingestion`

| Key | Default | Range | What it does | Tuning |
|---|---|---|---|---|
| `target_fps` | `3` | > 0 | Frames per second sampled from the source (by timestamp, so it works with any source rate). Path A runs on each sampled frame. The per-frame budget is `1000 / target_fps` ms; overruns are logged as *deadline misses*. | **Raise** (4–6) for faster time-to-alarm if the GPU keeps up. **Lower** (1–2) on weak edge devices. Changing it changes how many frames fit in `persistence_window_sec`, so re-check `min_persistence_frames`. |
| `ring_buffer_seconds` | `10` | > 0 | Seconds of recent frames kept in memory. Evidence crops for the VLM (T-2 s, T-1 s, T0) come from this buffer. Buffer length = `target_fps × ring_buffer_seconds`. | Keep ≥ 3. Lower it to save RAM on a 4 GB Jetson (each 1080p frame is about 6 MB). |

### `path_a` — detector, tracker, physics gate

The detector is a learned model with frozen weights. Its confidences are uncalibrated scores between 0 and 1, not probabilities, and each detector has its own scale. The "physics gate" is a set of hand-tuned motion and growth heuristics, not a physical model. Everything after the detector is a fixed rule.

| Key | Default | Range | What it does | Tuning |
|---|---|---|---|---|
| `detector` | `"yolo"` | `yolo` \| `rtdetr` | Detector backend (both through Ultralytics). | `rtdetr` (RT-DETR-L) catches more faint smoke but takes ~6× longer per frame. `yolo` (YOLO11s) is fast but missed most smoke on low-res CCTV in our benchmark. **Re-check the thresholds after switching**: the confidence scales differ. |
| `model_paths.yolo`, `model_paths.rtdetr` | `models/firedetect-11s.pt`, `models/fire_rtdetr.pt` | path | Weights for each backend, relative to the repo root. The model must have `fire` and/or `smoke` classes. | Point to your own fine-tuned weights here. |
| `imgsz` | `640` | multiple of 32 | Inference resolution. | **Lower** (480, 416) for speed on Jetson. **Raise** (800, 960) to catch small or distant smoke on high-res cameras, at a higher latency cost. |
| `detect_conf` | `0.25` | 0–1 | Minimum detector confidence for a box to start or extend a track. Boxes below it are ignored. | Lower (0.15–0.20) to give the tracker more weak smoke evidence; more boxes means more pre-alarms. Must stay ≤ `pre_alarm_score`. |
| `iou_match_threshold` | `0.25` | 0–1 | IoU needed to match a new box to an existing track. Kept loose because smoke drifts and grows. | Raise (0.35–0.5) if separate objects merge into one track. Lower (0.15) if one plume keeps getting new track ids. |
| `track_expiry_sec` | `2.0` | > 0 | A track that is not seen for this long is dropped. | Raise (3–5) for smoke that fades in and out. Lower to stop stale tracks from re-matching. |
| `persistence_window_sec` | `3.0` | > 0 | Sliding window used for the track score and the physics gate. | Longer windows are steadier but slower to react. |
| `min_persistence_frames` | `5` | 1 … `target_fps × persistence_window_sec` | Frames a track needs inside the window before the physics gate can pass. At 3 FPS × 3 s there are ~9 frames, so 5 means "seen in more than half of them". | Raise for fewer flicker false alarms. Lower for faster alarms. |
| `track_score_top_k` | `3` | ≥ 1 | Track score = mean of the top-k detector confidences in the window. | k = 1 reacts to a single strong frame (fast, noisier). Larger k needs consistent confidence (steadier, slower). |
| `min_area_growth_ratio` | `1.15` | > 1 | Motion cue 1 (growth): median box area of the last third of the window ÷ median of the first third. | Raise (1.25+) on sites with steady non-fire plumes such as steam. Lower (1.05) for slow smoke in large rooms. |
| `min_flow_norm` | `0.010` | ≥ 0 | Motion cue 2 (flow): mean optical-flow magnitude inside the box ÷ box diagonal, per sampled frame. Direction-agnostic, so it works for smoke pushed sideways by wind or ventilation. | Raise where static fire-coloured objects (lamps, signs) cause pre-alarms. |
| `min_upward_flow_norm` | `0.005` | ≥ 0 | Motion cue 3 (upward flow): mean upward flow ÷ box diagonal. | Raise for scenes with rising non-fire motion such as exhaust. |
| `pre_alarm_score` | `0.25` | `detect_conf` … `r2_low_conf_score` | Track score (with the gate passed) that raises an operator **pre-alarm** (amber). Pre-alarms never fire the relay. | Raise to get fewer operator pings. Lower for earlier warnings. |

**How the physics gate decides:** it passes when the track has at least `min_persistence_frames` frames in the window **and at least one** of the three cues reaches its threshold (growth **or** flow **or** upward flow). Raising one cue's threshold only helps if the other two cues also fail on your nuisance.

### `path_a.relay_rules` — alarm rules

These rules are the only way to fire the relay. Both need the physics gate to pass.

| Key | Default | Range | What it does | Tuning |
|---|---|---|---|---|
| `r1_high_conf_score` | `0.80` | > `r2_low_conf_score` | **R1, high confidence:** fire immediately when the track score reaches this value. | Lower for faster alarms on obvious fires (more false relays). Raise if bright nuisances reach high scores. |
| `r2_low_conf_score` | `0.40` | `pre_alarm_score` … < `r1_high_conf_score` | **R2, sustained:** the track score must stay at or above this value… | Lower to catch faint, slow smoke. |
| `r2_sustain_sec` | `20.0` | > 0 | …continuously for this many seconds. Any frame below the score or failing the gate resets the timer. | Shorter = faster alarms on faint smoke, more false relays. Longer = quieter, slower. |

The relay **latches** once fired and stays on until an operator resets it. There is no cooldown or auto-reset, by design (INV-4).

### `hard_negative_memory`

A list of operator-labelled false positives (steam vent, headlights, reflections). This is retrieval, not training. VISD27 stores an OpenCLIP image embedding of each labelled crop in a FAISS index, and later compares new pre-alarms against it by cosine similarity and box overlap. No model weights change. A matching **pre-alarm** is recorded but not notified. Relay alarms are never checked against this memory.

| Key | Default | Range | What it does | Tuning |
|---|---|---|---|---|
| `storage_dir` | `data/hard_negatives` | path | Where the FAISS index and `metadata.json` are stored. | Use one directory per deployment; back it up. |
| `embedder_model` | `ViT-B-32` | OpenCLIP model name | Image embedder for crops. | Larger models (`ViT-L-14`) separate look-alikes better but are slower and use more memory. Changing it makes old entries unusable: clear `storage_dir`. |
| `embedder_pretrained` | `laion2b_s34b_b79k` | OpenCLIP tag | Weights for the embedder. | Must be a valid tag for `embedder_model`. |
| `crop_padding_frac` | `0.05` | 0–1 | Padding around the box before embedding. Kept tight so the background does not dominate the match. | Keep small. Larger values match on scenery instead of the nuisance itself. |
| `similarity_threshold` | `0.88` | 0–1 (cosine) | Minimum embedding similarity to count as the same nuisance. | **Raise** (0.92) if real smoke gets muted near a taught nuisance. **Lower** (0.82) if the same nuisance keeps notifying. |
| `spatial_iou_threshold` | `0.30` | 0–1 | The new box must also overlap the taught box by this IoU, so a nuisance at the door does not mute the same-looking thing elsewhere. | Raise for fixed cameras with precise positions. Lower for PTZ or wobbly mounts. |
| `default_ttl_days` | `30` | > 0 | Entries expire after this many days, so the scene must be re-confirmed. | Shorter for seasonal nuisances. |
| `max_entries_per_camera` | `50` | ≥ 1 | Cap on active entries per camera. New entries are refused once it is reached. | Keep low: many entries mean an over-labelled camera that may hide real events. |
| `require_approver` | `true` | bool | Adding an entry needs a second person (approver). | Keep `true` outside lab use. |

A pre-alarm is muted only when an entry is **active, not expired, similarity ≥ `similarity_threshold` and box IoU ≥ `spatial_iou_threshold`**, all on the same camera.

### `path_b_vlm`

The advisory VLM, a generative model. It sets notification priority and the summary text only. It decodes greedily (temperature 0), but its output can still change with the model version, prompt and site context, and it can be wrong. Whatever it returns, times out or crashes on, the relay is unaffected (INV-1, INV-3).

| Key | Default | Range | What it does | Tuning |
|---|---|---|---|---|
| `provider` | `"ollama"` | `ollama` | VLM backend. | Ollama is the only provider so far; others are welcome as PRs. |
| `model_name` | `"qwen3-vl:4b-instruct"` | Ollama tag | Model to call. "thinking" variants are rejected because they break strict JSON output. | Smaller models (2B) for 4 GB Jetsons; larger (8B) for better verdicts on a desktop GPU. Run `ollama pull <tag>` first. |
| `timeout_sec` | `30` | > 0 | Per-request timeout. On timeout the event stays `unverified`. | Raise on slow devices; lower if late verdicts are useless to operators. |
| `num_crop_frames` | `3` | ≥ 1 | Full-resolution crops sent from the ring buffer (T-2 s, T-1 s, T0 with the default). | More frames show motion better but cost tokens and time. |
| `crop_padding_frac` | `0.50` | ≥ 0 | Padding around the box for VLM crops. Generous, so the model sees local context. | Raise for small boxes. |
| `crop_max_side_px` | `512` | px | Downscale each crop to this longest side. | Lower to speed up the VLM. |
| `context_frame_max_side_px` | `768` | px | One full frame with the box drawn, downscaled to this size. | Lower to speed up; raise if the scene matters. |
| `max_queue` | `4` | ≥ 1 | Pending VLM requests. When full, the **oldest** pending request is dropped (`dropped_stale`). | Raise if many cameras share one VLM; keep small so verdicts stay current. |
| `num_ctx` | `8192` | tokens | Ollama context window. 3 crops + 1 context frame exceed Ollama's 4096 default. | Raise if you add frames; lower to save VRAM. |
| `keep_alive` | `"30m"` | Ollama duration | How long Ollama keeps the model loaded between events. | `"-1"` keeps it loaded forever (no cold starts); `"0"` frees VRAM right away. |
| `warmup` | `true` | bool | Loads the model when the worker starts, so the first event does not time out. | Turn off for quick tests. |
| `site_context` | `[]` (shipped config has 3 examples) | list of strings | Plain-language facts about the site, added to every VLM prompt. Also editable in the dashboard (**Hard negatives** tab), with author and version. | One fact per line. Describe normal nuisances and what is critical, e.g. "White steam from the boiler pipe on the left is normal." |

### `notifications`

| Key | Default | Range | What it does | Tuning |
|---|---|---|---|---|
| `cooldown_sec` | `15.0` | ≥ 0 | A new pre-alarm with the same label on the same camera within this time is recorded and shown, but gets no operator ping and no VLM call (`skipped_cooldown`). Detectors such as RT-DETR split one fire into several tracks, so this stops floods. **Never applies to the relay.** | Raise for busy scenes; set `0` to notify on every pre-alarm. |

### `relay_mock` and `logs`

| Key | Default | What it does |
|---|---|---|
| `relay_mock.log_path` | `data/logs/relay_events.jsonl` | Append-only log of relay triggers and resets. Replace `relay_mock.py` with a real output driver (GPIO, Modbus, ONVIF) for hardware. |
| `logs.dir` | `data/logs` | Alerts, crops, VLM evidence and benchmark results. |

---

## Validation rules

`src/config_loader.py` refuses to start when:

| Rule | Why |
|---|---|
| `r1_high_conf_score > r2_low_conf_score ≥ pre_alarm_score ≥ detect_conf` | Alarm levels must be ordered: a box too weak to track can't raise a pre-alarm, and a pre-alarm can't outrank an alarm. |
| `min_persistence_frames ≤ target_fps × persistence_window_sec` | Otherwise the gate can never pass and the relay can never fire. |
| `path_a.model_paths` has an entry for `path_a.detector` | The selected backend needs weights. |
| `path_b_vlm.model_name` is not a "thinking" variant (Ollama) | Thinking output breaks the strict JSON the verifier expects. |

The detector also refuses weights with no fire or smoke class (names such as `fire`, `flame` and `smoke` are mapped by `normalize_label`).

---

## Tuning recipes

Change one thing at a time, and check each change on the benchmark (see the workflow below).

| Symptom | Look at (run with `smoke_run.py`, or open the event in the dashboard) | Try |
|---|---|---|
| **Fire is visible but the relay never fires**, and track scores sit just below R1 | Max track score per track vs. `r1_high_conf_score` | Lower `r1_high_conf_score` a little (e.g. 0.80 → 0.75 for RT-DETR-L). Check false relays on the benchmark. |
| Relay never fires and **one plume keeps getting new track ids**, so R2 never reaches `r2_sustain_sec` | Many short tracks with gaps in the Events list | Lower `iou_match_threshold`, raise `track_expiry_sec`, or shorten `r2_sustain_sec`. |
| A **high-score track never passes the physics gate** (large, slow plume) | `area_growth_ratio`, `mean_flow_norm`, `mean_upward_flow_norm` on the event | Lower `min_area_growth_ratio` (1.10) or `min_flow_norm` (0.006). Flow is divided by the box diagonal, so a box covering a whole frame needs smaller thresholds. |
| **False relays** from lamps, signs, sunsets | Gate cues are small but the score is high | Raise `min_flow_norm` / `min_area_growth_ratio`; raise `r1_high_conf_score`; fine-tune the detector with these hard negatives. |
| **Too many operator pings** for the same plume | Many pre-alarms with the same label | Raise `notifications.cooldown_sec` or `pre_alarm_score`. |
| A **steam vent / headlights** keep notifying | Same place, same look | Label it in the dashboard (**Not a fire? Teach it…**) and add a `site_context` line. |
| **Real smoke muted** near a taught nuisance | `NOTIFICATION_SUPPRESSED_HNM` on a real event | Raise `similarity_threshold` and/or `spatial_iou_threshold`; deactivate the entry. (Relay alarms are never muted.) |
| **Deadline misses** in the log / slow on Jetson | `Path A ms/frame` vs. `1000 / target_fps` | Use `yolo`, lower `imgsz`, or lower `target_fps`. Export a TensorRT engine. |
| VLM verdicts **time out** | `vlm_status=timeout` | Raise `timeout_sec`, lower `crop_max_side_px` / `context_frame_max_side_px`, use a smaller model, set `keep_alive: "-1"`. |
| Small or distant smoke is missed | No boxes at all | Raise `imgsz`; lower `detect_conf`; use `rtdetr`. |

### Worked example: `fire_1838133792.mp4` with RT-DETR-L

With the defaults, RT-DETR-L raises five pre-alarms on this clip but **no relay**:

- the **smoke** track scores 0.94 but never passes the gate: the box covers the whole plume, so growth is 1.10 (< 1.15), flow 0.0066 (< 0.010) and upward flow 0.0017 (< 0.005);
- the **flame** tracks pass the gate but peak at **0.78**, just below R1 (0.80), and the flames get a new track id every few seconds, so R2 never sees 20 s of one track.

With `r1_high_conf_score: 0.75`, R1 fires at 1.3 s. Loosening the tracker alone (`iou_match_threshold: 0.10`, `track_expiry_sec: 3.0`) is not enough. But on the CCTV benchmark (`eval/manifest_cctv.csv`, RT-DETR-L, Path A) the same change keeps relay recall at 6/9 and raises **false relays from 1 to 4** (precision 0.86 → 0.60). So the shipped default stays at 0.80. Use 0.75 only in a per-site config, after your own benchmark shows it is safe. The real fixes are a scale-aware physics gate for large plumes and track association that survives fragmenting flames; both are open issues.

---

## A safe tuning workflow

1. **Collect clips from your cameras**, with fire/smoke and the nuisances you actually see (steam, headlights, people, weather). Label each clip in a manifest (`eval/manifest.example.csv` shows the format) and split it into `calibration` and `test`, preferably from different days.
2. **Copy the config** for the site: `cp config.yaml configs/my-site.yaml`.
3. **Baseline:** `python eval/benchmark.py --manifest eval/my_manifest.csv --config configs/my-site.yaml --no-vlm --tag baseline`.
4. **Inspect misses and false alarms** in the dashboard (`python ui/server.py --config configs/my-site.yaml`). Open each event and read its track score and physics values.
5. **Change one parameter**, re-run the benchmark with a new `--tag`, and compare `eval_summary_<tag>.md`. Accept only changes that improve the test split without adding missed hazards.
6. **Label hard negatives and write site context** only after Path A is tuned. They reduce operator noise, not relay alarms.
7. **Record** the final config and benchmark summary next to the deployment, so anyone can see why each value was chosen.

> Rule of thumb: tune for **no missed fires first**, then reduce false relays with the physics gate and better training data, and only then reduce operator noise with the cooldown, hard negatives and the VLM.
