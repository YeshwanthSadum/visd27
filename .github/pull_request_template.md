## What and why

## How it was tested
- [ ] `python -m pytest -q` passes
- [ ] `cd dashboard && npm run lint && npm run build` (if the UI changed)
- [ ] Benchmark before/after attached (if detection behaviour or thresholds changed)

## Safety
- [ ] This PR does not let advisory code (HNM, VLM, dashboard) set, clear or delay the relay
- [ ] If it touches `path_a_detector.py`, `pipeline.py` or `relay_mock.py`: why it is safe:
