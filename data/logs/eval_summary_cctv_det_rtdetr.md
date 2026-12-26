# VISD27 benchmark (test split only)

> WARNING: 9 positive events and 0.01 negative camera-hours in the test split. Below 20 positives / 10 camera-hours the numbers are anecdotal.

| Stream | TP | FN | Recall | Precision | FA | FA / cam-h | TTD median s | TTD P90 s |
|---|---|---|---|---|---|---|---|---|
| Mode 1: raw detector (conf >= R1) | 6 | 3 | 0.67 | 0.33 | 12 | 356.53 | -0.10 | 3.89 |
| Mode 2: Path A relay alarms | 6 | 3 | 0.67 | 0.86 | 1 | 29.71 | 0.73 | 24.21 |
| Mode 2: Path A operator notifications (no HNM/VLM) | 7 | 2 | 0.78 | 0.47 | 8 | 237.69 | 0.13 | 1.60 |
| Mode 3: full system relay alarms (== mode 2 by INV-1) | 6 | 3 | 0.67 | 0.86 | 1 | 29.71 | 0.73 | 24.21 |
| Mode 3: full system operator notifications | 7 | 2 | 0.78 | 0.47 | 8 | 237.69 | 0.13 | 1.60 |

- Nuisance-notification reduction, mode 3 vs mode 2: **0.0 %** (8 -> 8)
- Missed-hazard rate due to Path B / HNM: **0** of 9 positive events
- Path A latency per frame: mean 125.3 ms, P95 140.7 ms
- VLM latency: mean - ms, P95 - ms, timeout rate 0.00; statuses: {'pending': 55, 'skipped_cooldown': 40}