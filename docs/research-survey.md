# Research Survey: Hybrid ViT/RT-DETR and Detector+VLM Two-Stage Verification for CCTV Smoke & Fire Detection (2024–2026)

> **v1.1 corrections:**
> * The Florence-2 paper's venue and findings are restated: the VLM raised recall and lowered precision.
> * DetectiumFire figures are corrected.
> * SAFIRE model sizes are added.
> * The description of the distillation paper is narrowed to what its abstract states.
> * The bottom line is revised. Production frameworks are noted as non-safety-certified.

## Overview

Recent research (2024–2026) and production video-analytics frameworks are moving from pure CNN detectors towards **hybrid CNN-Transformer detectors (e.g., RT-DETR, Swin-enhanced YOLO)** and **detector + VLM two-stage pipelines** for smoke and fire on CCTV. The evidence so far shows these pipelines can improve recall or context. It does **not** yet quantify false-alarm reduction under conditions comparable to an approved fire detector.

---

## 1. Research Papers: Detector + VLM for CCTV Smoke & Fire

### An Integrated YOLO and VLM System for Fire Detection in Enclosed Environments *(Kim et al., HDC LABS; ICLR 2025 Workshop "I Can't Believe It's Not Better", PMLR v296, pp. 151–162)*

* An end-to-end system for **underground/indoor car park CCTV**, combining fine-tuned **YOLOv8s** with **Florence-2**.
* **Mechanism:** when Florence-2 confirms a fire/smoke context, the system **lowers YOLO's confidence threshold** (from τ_init to τ_mod) to increase sensitivity.
* **Reported effect (Table 1, from a secondary copy; check against the PMLR PDF):**
  * YOLOv8s alone scored fire/smoke precision .843/.944 and recall .835/.833.
  * With the VLM it scored precision .838/.931 and **higher** recall (e.g., .904).
  * In other words, the VLM was used to **raise recall at a small precision cost**, not to suppress false positives.
* The authors note that YOLO struggled with ambiguous fire/smoke boundaries and that real-world challenges remain.
* They used Stable Diffusion to synthesize smoke onto their own CCTV frames because real indoor car-park fire footage is scarce.
* **Relevance to VISD27:** this supports using a VLM as a sensitivity and context aid. It is not evidence for the claim that a VLM "kills false positives".

### Distilling Vision-Language Models for On-Device Fire Understanding *(Kazzazi, Liu, Khajavi; arXiv:2609.05782, Sept 2026)*

* A knowledge-distillation framework: large VLMs fine-tuned for fire understanding are compressed into compact students across several VLM families. The students were **deployed on commercial fire sensors**.
* Compact students keep most of their teachers' fire-understanding capability. Compression changes both accuracy and **failure modes**, and small students such as **Qwen2.5-0.5B** offer strong trade-offs.
* **Relevance:** supports the feasibility of a sub-1B to 3B on-device Path B model. The changed failure modes argue for keeping Path B out of the safety function.

### Multimodal Fire/Smoke Benchmarks

* **DetectiumFire** *(arXiv:2511.02495; NeurIPS 2025 poster)*: **22.5k high-resolution fire-related images and 2.5k real-world fire-related videos**, with bounding-box annotations and detailed text prompts. Validated for detection, diffusion-based generation and vision-language reasoning. Available on Kaggle.
* **SAFIRE** *(arXiv:2609.07823, Sept 2026)*: 83k captioned images from 20 scenarios and 193k multiple-choice VQA items across ten evaluation dimensions.
  * Ten open-source MLLMs of **8B–38B parameters** averaged **61.9%** accuracy.
  * Fine-tuning vision encoders on 7% of the domain data raised fire-scene classification accuracy from 20.1% to 64.5%.
  * **Implication:** the 1B–4B models planned for edge use are smaller than any model tested and should be expected to do worse out of the box. Domain fine-tuning is required, not optional.

---

## 2. Research Papers: ViT, Swin, and RT-DETR for Smoke Detection

### RT-DETR-Smoke *(MDPI Fire, April 2025)* & Smoke Detection Transformer *(MDPI Fire, Dec 2024)*

* Extended **RT-DETR** for smoke with **Coordinate Attention** and hybrid multi-scale feature fusion, to capture blurry, translucent smoke boundaries in low-light and complex outdoor scenes.

### FSD-Net: Swin Transformer + YOLOv11s *(Informatica, 2026)*

* Replaced standard blocks in **YOLOv11s** with a **Swin Transformer module (`C3Swin`)** and added a shallow `P2` detection layer, targeting small, distant plumes and noisy outdoor backgrounds.

### Wildfire Smoke Detection System *(arXiv:2311.10116)*

* **Cautionary finding:** a vanilla Swin Transformer did **worse** than the CNN-based YOLOX on real surveillance feeds for faint smoke textures. It only overtook the CNN after a custom *Cross Contrast Patch Embedding (CCPE)* module and **hard-negative mining** from previous YOLO false alarms.

> The citations in §2 were not re-verified in the v1.1 review. Check venue and details before external use.

---

## 3. Production Frameworks Using the Detector → VLM Pattern

Both frameworks below implement the pattern for RTSP CCTV. **Neither is a safety-approved fire detector.** They show that the pattern is practical to engineer, not that it is certifiable.

### NVIDIA AI Blueprint for Video Search and Summarization (VSS)
*GitHub: `NVIDIA-AI-Blueprints/video-search-and-summarization`*

* Built on **NVIDIA DeepStream** + **NvDCF tracking** + VLMs (e.g., NVILA, Cosmos).
* An **Alert Verification** pipeline: fast detection and tracking produce candidate alerts, which go to a VLM with bounding-box overlays (Set-of-Mark prompting) for verification before operators are notified.
* Exposes REST and MCP interfaces.

### Frigate NVR (GenAI integration)
*GitHub: `blakeblackshear/frigate`*

* An open-source NVR for RTSP streams: local detectors (YOLO/ONNX/TensorRT), motion masks and zones, and `genai` hooks that send event snapshots to a local or API VLM for descriptions.

---

## Bottom Line: What the Literature Supports

* **Don't rely on a vanilla ViT alone.** Hybrid CNN-Transformer detectors and CNN-first designs hold up better on faint, early-stage smoke.
* **Detector + VLM is a well-established *engineering* pattern for adding context and triage.** Published evidence so far shows recall and context gains (Kim et al. 2025). It does not show a quantified false-alarm reduction at the standard of an approved fire detector. Small open VLMs are weak out of the box (SAFIRE), and distillation changes failure modes. **Keep the VLM advisory and outside the alarm path, and fine-tune it on domain data.**
* **Data beats architecture.** The highest-impact levers across these papers are **domain-specific hard negatives** (false positives from your own cameras) and **synthetic smoke on your own CCTV backgrounds**. For an approval-grade product, add **standard test fires** (EN 54-7 TF1–TF8, as used by VdS 3847) and **video** (not only image) training data for temporal models.
* **Evidence gap to close:** no source here reports false alarms per camera-hour or time-to-alarm for a detector+VLM system on industrial sites. Field trials must produce those numbers before any reduction target is stated as fact.

## References

* Kim et al., *An Integrated YOLO and VLM System for Fire Detection in Enclosed Environments*, PMLR v296 (2025): https://proceedings.mlr.press/v296/kim25a.html
* Kazzazi, Liu, Khajavi, *Distilling Vision-Language Models for On-Device Fire Understanding*, arXiv:2609.05782: https://arxiv.org/abs/2609.05782
* *DetectiumFire*, arXiv:2511.02495: https://arxiv.org/abs/2511.02495
* *SAFIRE*, arXiv:2609.07823: https://arxiv.org/abs/2609.07823
* *Wildfire Smoke Detection System*, arXiv:2311.10116: https://arxiv.org/abs/2311.10116
* NVIDIA VSS Blueprint: https://github.com/NVIDIA-AI-Blueprints/video-search-and-summarization
* Frigate NVR: https://github.com/blakeblackshear/frigate
