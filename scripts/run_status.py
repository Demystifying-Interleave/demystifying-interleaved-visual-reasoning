"""Small helper so every training/eval script writes the observation files the remote workflow
expects (runs/<exp>/status.json + metrics.jsonl), which are read from the Mac with `watch.sh`.

    from run_status import RunStatus
    rs = RunStatus()                      # uses $LUMM_RUN_DIR (set by remote/tmux_wrap.sh) or ./runs/<exp>
    rs.update(state="running", total_steps=N, config=vars(args))
    for step, ...:
        rs.log_metrics(step=step, loss=float(loss), lr=lr)   # one JSON line per call
        if step % 50 == 0: rs.update(step=step, loss=float(loss))
    rs.update(state="done")

Both methods are cheap and safe to call from rank 0 only (pass `enabled=rank == 0`).
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any


class RunStatus:
    def __init__(self, run_dir: str | os.PathLike | None = None, enabled: bool = True):
        if run_dir is None:
            run_dir = os.environ.get("LUMM_RUN_DIR") or Path("runs") / os.environ.get("LUMM_EXP", "untitled")
        self.run_dir = Path(run_dir)
        self.enabled = enabled
        if enabled:
            self.run_dir.mkdir(parents=True, exist_ok=True)
        self.status_path = self.run_dir / "status.json"
        self.metrics_path = self.run_dir / "metrics.jsonl"
        self._t0 = time.time()

    @staticmethod
    def _now() -> str:
        return time.strftime("%Y-%m-%dT%H:%M:%S")

    def read(self) -> dict[str, Any]:
        try:
            return json.loads(self.status_path.read_text())
        except Exception:
            return {}

    def update(self, **fields: Any) -> None:
        """Merge `fields` into status.json (atomic rewrite)."""
        if not self.enabled:
            return
        cur = self.read()
        cur.update(fields)
        cur["updated"] = self._now()
        cur["elapsed_s"] = round(time.time() - self._t0, 1)
        tmp = self.status_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(cur, indent=1, default=str))
        os.replace(tmp, self.status_path)

    def log_metrics(self, **row: Any) -> None:
        """Append one JSON line to metrics.jsonl."""
        if not self.enabled:
            return
        row.setdefault("t", self._now())
        with self.metrics_path.open("a") as f:
            f.write(json.dumps(row, default=str) + "\n")
