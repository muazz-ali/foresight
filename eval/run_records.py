"""Run bookkeeping for scripts/eval_policy.py (numpy + stdlib only; torch / Isaac optional).

  * ``build_run_meta`` / ``write_run_meta``: one ``run_meta.json`` per output dir with
    everything needed to reproduce a run (git sha + dirty flag, argv, parsed args, resolved
    tracking params, noise file text + sha256, wrist mount, checkpoint digests, versions).
  * ``crash_record``: the metrics.jsonl line of an episode that raised (tax "crashed").
  * ``done_episodes``: (speed, seed) pairs already in metrics.jsonl, for ``--resume``.
  * ``outcome_summary``: n / n_crashed / success over all and over completed episodes.
  * ``dumps``: ``json.dumps`` that never raises on numpy / paths / dataclasses.
"""

from __future__ import annotations

import dataclasses
import datetime as _dt
import hashlib
import json
import platform
import socket
import subprocess
import sys
import traceback as _tb
from pathlib import Path
from typing import Any

import numpy as np

CRASHED = "crashed"
_DIGEST_MAX_BYTES = 64 * 1024 * 1024  # sha256 of the first 64 MB of a big checkpoint


def _default(o: Any) -> Any:
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    if dataclasses.is_dataclass(o) and not isinstance(o, type):
        return dataclasses.asdict(o)
    if isinstance(o, (set, frozenset, tuple)):
        return list(o)
    return str(o)


def dumps(obj: Any, **kw) -> str:
    """``json.dumps`` with a fallback for numpy, dataclasses, sets and anything else (str)."""
    return json.dumps(obj, default=_default, **kw)


def git_info(root: Path) -> dict[str, Any]:
    """``{"sha", "dirty"}``; None values when git is missing or ``root`` is no repository."""
    out: dict[str, Any] = {"sha": None, "dirty": None}
    try:
        out["sha"] = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True,
                                    text=True, timeout=10, check=True).stdout.strip() or None
        st = subprocess.run(["git", "-C", str(root), "status", "--porcelain"], capture_output=True, text=True,
                            timeout=10, check=True).stdout
        out["dirty"] = bool(st.strip())
    except (OSError, subprocess.SubprocessError):
        pass
    return out


def file_digest(path: str | Path | None, max_bytes: int = _DIGEST_MAX_BYTES) -> dict[str, Any] | None:
    """sha256 of a file (first ``max_bytes`` only when bigger; ``partial`` says so) + size + mtime.
    A directory (e.g. a LeRobot ``pretrained_model``) digests each regular file inside it."""
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        return {"path": str(p), "exists": False}
    if p.is_dir():
        return {"path": str(p), "files": {str(f.relative_to(p)): file_digest(f, max_bytes)
                                          for f in sorted(p.rglob("*")) if f.is_file()}}
    st = p.stat()
    h = hashlib.sha256()
    n = 0
    with open(p, "rb") as fp:
        while n < max_bytes:
            b = fp.read(min(1 << 20, max_bytes - n))
            if not b:
                break
            h.update(b)
            n += len(b)
    return {"path": str(p), "sha256": h.hexdigest(), "partial": st.st_size > n, "size": st.st_size,
            "mtime": st.st_mtime}


def _versions() -> dict[str, Any]:
    v: dict[str, Any] = {"python": sys.version.split()[0], "numpy": np.__version__}
    try:
        import torch  # noqa: PLC0415

        v["torch"] = torch.__version__
        v["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            v["gpu"] = torch.cuda.get_device_name(0)
    except Exception:  # noqa: BLE001 — optional
        pass
    return v


def mount_meta(mount: Any) -> dict[str, Any] | None:
    """Wrist mount (pos, quat, intrinsics …) as plain json, or None."""
    if mount is None:
        return None
    try:
        return json.loads(dumps(dataclasses.asdict(mount)))
    except TypeError:
        return {"repr": repr(mount)}


def build_run_meta(args: Any, *, root: Path, track_cfg: Any = None, mount: Any = None,
                   checkpoints: dict[str, str | None] | None = None, argv: list[str] | None = None) -> dict:
    """Everything needed to tell two runs apart (see module docstring)."""
    noise_path = getattr(args, "track_noise", None)
    noise = None
    if noise_path:
        p = Path(noise_path)
        text = p.read_text() if p.is_file() else None
        noise = {"path": str(p), "text": text,
                 "sha256": None if text is None else hashlib.sha256(text.encode()).hexdigest()}
    track = None
    if track_cfg is not None:
        track = {"config": track_cfg.to_meta() if hasattr(track_cfg, "to_meta") else dataclasses.asdict(track_cfg)}
        if hasattr(track_cfg, "resolved"):
            track.update(track_cfg.resolved())
    return {
        "start_time": _dt.datetime.now().astimezone().isoformat(),
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "git": git_info(root),
        "argv": list(sys.argv if argv is None else argv),
        "args": {k: v for k, v in vars(args).items() if not k.startswith("_")},
        "track": track,
        "noise_file": noise,
        "wrist_mount": mount_meta(mount),
        "checkpoints": {k: file_digest(v) for k, v in (checkpoints or {}).items()},
        "versions": _versions(),
    }


def write_run_meta(out_dir: str | Path, meta: dict, name: str = "run_meta.json") -> Path:
    p = Path(out_dir) / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(dumps(meta, indent=2))
    return p


def crash_record(ex: BaseException, *, seed: int, speed: float, config: dict | None = None,
                 tb: str | None = None) -> dict[str, Any]:
    """metrics.jsonl line of an episode that raised: ``failure`` = "crashed" plus the error."""
    return {
        "speed_m_s": float(speed),
        "seed": int(seed),
        "success": False,
        "failure": CRASHED,
        "crashed": True,
        "error_type": type(ex).__name__,
        "error_msg": str(ex),
        "traceback": tb if tb is not None else "".join(_tb.format_exception(type(ex), ex, ex.__traceback__)),
        "config": config or {},
    }


def read_metrics(path: str | Path) -> list[dict]:
    """metrics.jsonl lines (a torn last line from a killed run is skipped)."""
    p = Path(path)
    if not p.is_file():
        return []
    out = []
    for line in p.read_text().splitlines():
        if not line.strip():
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def done_episodes(path: str | Path) -> set[tuple[float, int]]:
    """(round(speed, 4), seed) of every episode already recorded (crashed ones included:
    a deterministic crash would only crash again; delete its line to retry it)."""
    return {(round(float(r["speed_m_s"]), 4), int(r["seed"])) for r in read_metrics(path)
            if "speed_m_s" in r and "seed" in r}


def is_crashed(rec: dict) -> bool:
    return bool(rec.get("crashed")) or rec.get("failure") == CRASHED


def outcome_summary(recs: list[dict]) -> dict[str, Any]:
    """n, n_crashed, n_completed, success over all episodes and over completed ones."""
    n = len(recs)
    done = [r for r in recs if not is_crashed(r)]
    succ = sum(bool(r.get("success")) for r in recs)
    return {
        "n": n,
        "n_crashed": n - len(done),
        "n_completed": len(done),
        "success_all": succ / n if n else None,
        "success_completed": succ / len(done) if done else None,
    }
