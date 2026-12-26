"""Append one JSON line per request. This file is the raw material for online
eval and debugging: every stage's input, output, latency and the config used."""
import json
import logging
import threading
from pathlib import Path

log = logging.getLogger(__name__)


class Tracer:
    def __init__(self, path: Path | None):
        self.path = Path(path) if path else None
        self._lock = threading.Lock()
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, record: dict) -> None:
        if not self.path:
            return
        try:
            line = json.dumps(record, ensure_ascii=False, default=str)
            with self._lock, open(self.path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
        except OSError:
            log.exception("could not write trace")  # tracing must never break a request
