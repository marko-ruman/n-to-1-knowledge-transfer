"""Lightweight streaming JSONL experiment logger and run metadata recorder."""

from __future__ import annotations

import json
import platform
import socket
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch


class JSONLLogger:
    """Append-only JSON Lines logger with immediate flush for live run monitoring."""

    def __init__(self, path: str | Path, overwrite: bool = True) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if overwrite and self.path.exists():
            self.path.unlink()

    def log(self, record: dict[str, Any]) -> None:
        payload = {"timestamp": datetime.now(timezone.utc).isoformat(), **record}
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(payload) + "\n")
            f.flush()


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read all valid JSON objects from a .jsonl file."""
    p = Path(path)
    if not p.exists():
        return []
    records: list[dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                records.append(json.loads(s))
    return records


def _git_commit_hash() -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or None
    except Exception:
        return None


def write_run_metadata(
    out_dir: str | Path,
    args_dict: dict[str, Any],
    extra: dict[str, Any] | None = None,
    filename: str = "meta.json",
) -> Path:
    """Write run environment, hardware, git commit, and CLI arguments to meta.json."""
    p = Path(out_dir)
    p.mkdir(parents=True, exist_ok=True)
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
    gpu_vram_gb = (
        round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2)
        if torch.cuda.is_available()
        else 0.0
    )
    meta = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": gpu_name,
        "gpu_vram_gb": gpu_vram_gb,
        "git_commit": _git_commit_hash(),
        "args": args_dict,
        "extra": extra or {},
    }
    out_path = p / filename
    out_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out_path
