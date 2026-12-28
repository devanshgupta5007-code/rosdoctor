"""Shared subprocess launcher, ROS 2 CLI helpers, and Issue data types."""

from __future__ import annotations

import os
import shlex
import subprocess
from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class Issue:
    severity: str  # "error" | "warn"
    kind: str
    message: str
    hint: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        if d["hint"] is None:
            d.pop("hint")
        return d


def parse_launcher(launcher: str | list[str] | None) -> list[str]:
    """Resolve launcher from CLI flag or ROSDOCTOR_LAUNCHER env var."""
    if launcher is None:
        env = os.environ.get("ROSDOCTOR_LAUNCHER", "").strip()
        return shlex.split(env) if env else []
    if isinstance(launcher, str):
        return shlex.split(launcher) if launcher.strip() else []
    return [str(x) for x in launcher]


def run_ros2(
    launcher: list[str] | None,
    *args: str,
    timeout: float = 8.0,
) -> tuple[int, str, str]:
    """Run a `ros2 ...` command (optionally prefixed with a container/env launcher)."""
    cmd = [*(launcher or []), "ros2", *args]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout,
        )
        return proc.returncode, proc.stdout, proc.stderr
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout.decode(errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        return 124, out, f"Command timed out after {timeout:.1f}s: {' '.join(cmd)}"
    except OSError as exc:
        return 127, "", str(exc)
