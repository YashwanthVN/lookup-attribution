"""Immutable JSONL run logs. Paper tables/figures are built ONLY from these."""
import hashlib
import json
import platform
import subprocess
import time
import uuid
from pathlib import Path

LOG_DIR = Path("results/logs")


def _git_sha() -> str:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True,
                                      stderr=subprocess.DEVNULL).strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain"], text=True,
                                        stderr=subprocess.DEVNULL).strip()
        return sha + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


class RunLogger:
    def __init__(self, experiment: str, config: dict, seed: int):
        self.run_id = f"{experiment}-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
        self.path = LOG_DIR / experiment / f"{self.run_id}.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        cfg = json.dumps(config, sort_keys=True, default=str)
        self._write({
            "type": "meta", "run_id": self.run_id, "experiment": experiment, "seed": seed,
            "config": config, "config_hash": hashlib.sha256(cfg.encode()).hexdigest()[:12],
            "git_sha": _git_sha(), "python": platform.python_version(), "started": time.time(),
        })

    def _write(self, rec: dict) -> None:
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, default=str) + "\n")

    def log(self, type_: str, **fields) -> None:
        self._write({"type": type_, "t": time.time(), **fields})

    def metric(self, name: str, value: float, **ctx) -> None:
        self.log("metric", name=name, value=float(value), **ctx)