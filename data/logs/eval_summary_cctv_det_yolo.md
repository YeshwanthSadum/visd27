# VISD27 benchmark (test split only)

> WARNING: 9 positive events and 0.01 negative camera-hours in the test split. Below 20 positives / 10 camera-hours the numbers are anecdotal.

| Stream | TP | FN | Recall | Precision | FA | FA / cam-h | TTD median s | TTD P90 s |
|---|---|---|---|---|---|---|---|---|
| Mode 1: raw detector (conf >= R1) | 1 | 8 | 0.11 | 1.00 | 0 | 0.00 | 2.70 | 2.70 |
| Mode 2: Path A relay alarms | 1 | 8 | 0.11 | 1.00 | 0 | 0.00 | 96.70 | 96.70 |
| Mode 2: Path A operator notifications (no HNM/VLM) | 6 | 3 | 0.67 | 0.55 | 5 | 148.56 | 2.17 | 10.77 |
| Mode 3: full system relay alarms (== mode 2 by INV-1) | 1 | 8 | 0.11 | 1.00 | 0 | 0.00 | 96.70 | 96.70 |
| Mode 3: full system operator notifications | 6 | 3 | 0.67 | 0.55 | 5 | 148.56 | 2.17 | 10.77 |

- Nuisance-notification reduction, mode 3 vs mode 2: **0.0 %** (5 -> 5)
- Missed-hazard rate due to Path B / HNM: **0** of 9 positive events
- Path A latency per frame: mean 19.5 ms, P95 32.5 ms
- VLM latency: mean - ms, P95 - ms, timeout rate 0.00; statuses: {'pending': 22, 'skipped_cooldown': 13}