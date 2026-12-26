# Contributing to VISD27

Thanks for helping. VISD27 drives a fire alarm output, so this guide is a bit stricter than most. Please read it before your first PR.

## Ways to contribute

- **Code:** detectors, tracker, physics gate, VLM prompts, dashboard, Jetson/TensorRT support.
- **Data and benchmarks:** labelled CCTV clips (with permission to share), negative camera-hours, new manifests.
- **Hardware reports:** latency, memory and stability on Jetson or other edge boards. Hard numbers are very welcome.
- **Docs:** setup guides, tutorials, translations, fixes.
- **Issues:** bugs with reproduction steps, or proposals with a clear "why".

Issues labelled [`good first issue`](../../labels/good%20first%20issue) and [`help wanted`](../../labels/help%20wanted) are a good place to start.

## The safety rule

> **Advisory components must never influence the relay.**

Path A (`path_a_detector.py` → `pipeline.py` → `relay_mock.py`) is the only code allowed to fire the relay. The hard-negative memory and the VLM (`hard_negative_memory.py`, `path_b_vlm.py`, `vlm_worker.py`) are advisory. They may change notifications, priority and summary text, nothing else. The invariants INV-1 to INV-5 are listed in the [README](README.md#safety-invariants) and in `docs/implementation-spec.md` §1.1.

A PR that touches Path A, the pipeline ordering or the relay must:

1. keep `tests/test_safety_invariant.py` and `tests/test_relay_mock.py` passing without weakening them,
2. explain in the PR description why the change is safe, and
3. include benchmark numbers (before and after) when it changes detection behaviour or thresholds.

Never import the relay from advisory modules. A test checks this with the AST.

## Development setup

```bash
git clone https://github.com/<you>/visd27.git && cd visd27
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124  # or CPU wheels
pip install -r requirements.txt
python scripts/download_assets.py --only models
cd dashboard && npm ci && cd ..
```

Run the backend and the dashboard dev server with hot reload:

```bash
python ui/server.py --no-vlm          # API on :8000
cd dashboard && npm run dev           # UI on :5173, proxies /api to :8000
```

## Before you open a PR

```bash
python -m pytest -q                   # all tests must pass (no GPU or models needed)
cd dashboard && npm run lint && npm run build
```

If you changed detection behaviour, also run the benchmark and paste the summary table into the PR:

```bash
python scripts/download_assets.py --only cctv
python eval/benchmark.py --manifest eval/manifest_cctv.csv --detector rtdetr --no-vlm --tag mychange
```

## Pull request process

1. Fork the repo and branch from `main` (`feat/…`, `fix/…`, `docs/…`).
2. Keep PRs focused. One topic per PR is easier to review.
3. Add or update tests for behaviour changes.
4. Use clear commit messages in the imperative mood ("Add TensorRT backend", not "added stuff").
5. Open the PR against `main` and fill in the template. CI and one maintainer review are required. `main` is protected, so there are no direct pushes.

## Style

- **Python:** PEP 8, type hints on public functions, 120-column lines. Keep modules small and single-purpose. Put configuration in `config.yaml`, not in constants.
- **TypeScript/React:** follow the existing component layout. `npm run lint` must be clean.
- **UI colours:** red means relay alarm and amber means pre-alarm. Don't reuse them for anything else.
- **Docs:** short sentences, concrete numbers, no marketing claims. Label any result with its dataset and size.

## Data and licences

- Don't commit model weights, videos or run outputs. Add download URLs to `scripts/download_assets.py` instead.
- Only contribute data you have the right to share, and state its licence.
- Don't include faces, licence plates or other personal data in example images.

## Reporting security or safety issues

If you find a way for advisory code to affect the relay, or any other safety or security problem, **don't open a public issue**. Use GitHub's private vulnerability reporting ("Security" tab → "Report a vulnerability").

## Code of conduct

Be respectful and constructive. This project follows the [Contributor Covenant v2.1](https://www.contributor-covenant.org/version/2/1/code_of_conduct/).

By contributing, you agree that your contributions are licensed under the project's [AGPL-3.0 licence](LICENSE) (`AGPL-3.0-only`).
