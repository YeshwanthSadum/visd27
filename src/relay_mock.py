"""Latching hardware relay simulator (spec §6.5). INV-4: latches until explicit reset; no cooldown."""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Optional

from .schemas import AlertRecord


class HardwareRelayMock:
    def __init__(self, log_path: Path):
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.asserted: bool = False
        self.first_event_id: Optional[str] = None
        self.asserted_ts: Optional[float] = None
        self.trigger_count: int = 0

    def _log(self, row: dict) -> None:
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, default=str) + "\n")

    def trigger_relay(self, record: AlertRecord) -> None:
        if record.relay_rule is None or not record.relay_fired:
            raise ValueError("trigger_relay accepts only Path A relay records (relay_rule set, relay_fired=True)")
        with self._lock:
            self.trigger_count += 1
            if not self.asserted:
                self.asserted = True
                self.first_event_id = record.event_id
                self.asserted_ts = time.time()
                status = "asserted"
                print(f"[RELAY_1_FIRE_ALARM = TRUE] {record.event_id} | {record.relay_rule.value}", flush=True)
            else:
                status = "already_asserted"
            self._log({"wall_ts": time.time(), "action": "trigger", "status": status,
                       "record": record.model_dump(mode="json")})

    def reset(self, operator: str) -> None:
        if not (operator and operator.strip()):
            raise ValueError("Relay reset requires an operator name")
        with self._lock:
            was = self.asserted
            self.asserted = False
            self.first_event_id = None
            self.asserted_ts = None
            self._log({"wall_ts": time.time(), "action": "reset", "operator": operator, "was_asserted": was})
            print(f"[RELAY_1_FIRE_ALARM = FALSE] reset by {operator}", flush=True)
