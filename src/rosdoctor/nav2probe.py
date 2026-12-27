"""nav2probe: Static Nav2 YAML auditor and live goal-probe failure explainer."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from rosdoctor import __version__
from rosdoctor.common import Issue, parse_launcher, run_ros2


@dataclass
class Nav2AuditReport:
    params_path: str
    nodes_found: list[str] = field(default_factory=list)
    issues: list[Issue] = field(default_factory=list)

    @property
    def issue_count(self) -> int:
        return len(self.issues)

    def to_dict(self) -> dict[str, Any]:
        return {
            "params_path": self.params_path,
            "nodes_found": self.nodes_found,
            "issue_count": self.issue_count,
            "issues": [i.to_dict() for i in self.issues],
        }


def _extract_robot_radius(costmap_params: dict[str, Any]) -> float | None:
    if isinstance(costmap_params.get("robot_radius"), (int, float)):
        return float(costmap_params["robot_radius"])
    fp = costmap_params.get("footprint")
    if isinstance(fp, str) and fp.strip().startswith("["):
        try:
            pts = yaml.safe_load(fp)
            if isinstance(pts, list) and pts:
                return max(math.hypot(float(p[0]), float(p[1])) for p in pts if len(p) >= 2)
        except Exception:  # noqa: BLE001
            return None
    return None


def _find_inflation_radius(costmap_params: dict[str, Any]) -> float | None:
    for k, v in costmap_params.items():
        if isinstance(v, dict) and "inflation_radius" in v:
            return float(v["inflation_radius"])
        if k == "inflation_radius" and isinstance(v, (int, float)):
            return float(v)
    return None


def audit_nav2_params(
    params_path: str | Path,
    *,
    min_doorway_m: float = 0.0,
) -> Nav2AuditReport:
    """Audit a Nav2 params YAML file for common silent failures and tuning traps."""
    path = Path(params_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"nav2probe: params file not found: {path}")

    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise TypeError(f"nav2probe: invalid YAML root in {path}")

    issues: list[Issue] = []
    nodes_found = sorted(raw.keys())
    sim_times: dict[str, bool] = {}
    base_frames: dict[str, str] = {}

    def _collect_section(name: str, sec: Any) -> None:
        if not isinstance(sec, dict):
            return
        params = sec.get("ros__parameters")
        if isinstance(params, dict):
            if "use_sim_time" in params:
                sim_times[name] = bool(params["use_sim_time"])
            if isinstance(params.get("robot_base_frame"), str):
                base_frames[name] = params["robot_base_frame"]
        for subk, subv in sec.items():
            if subk != "ros__parameters" and isinstance(subv, dict):
                _collect_section(f"{name}/{subk}", subv)

    for k, v in raw.items():
        _collect_section(k, v)

    # 1. Mixed use_sim_time inside the same Nav2 YAML
    t_nodes = [n for n, v in sim_times.items() if v]
    f_nodes = [n for n, v in sim_times.items() if not v]
    if t_nodes and f_nodes:
        issues.append(
            Issue(
                "error",
                "SIM_TIME_MISMATCH",
                f"Mixed use_sim_time in {path.name}: True={t_nodes[:4]} vs False={f_nodes[:4]}",
                hint="Set use_sim_time consistently across all Nav2 nodes.",
            )
        )

    # 2. Inconsistent robot_base_frame
    unique_frames = set(base_frames.values())
    if len(unique_frames) > 1:
        issues.append(
            Issue(
                "error",
                "BASE_FRAME_MISMATCH",
                f"Conflicting robot_base_frame values: {base_frames}",
                hint="Use the same robot_base_frame (e.g. base_footprint or base_link) everywhere.",
            )
        )

    # 3. Inspect local_costmap and global_costmap geometry & inflation
    for cmap_key in ("local_costmap", "global_costmap"):
        cmap_root = raw.get(cmap_key)
        if not isinstance(cmap_root, dict):
            continue
        inner = cmap_root.get(cmap_key) if isinstance(cmap_root.get(cmap_key), dict) else cmap_root
        cparams = inner.get("ros__parameters") if isinstance(inner, dict) else None
        if not isinstance(cparams, dict):
            continue

        r_rad = _extract_robot_radius(cparams)
        inf_rad = _find_inflation_radius(cparams)
        if r_rad is None:
            issues.append(
                Issue(
                    "warn",
                    "MISSING_FOOTPRINT",
                    f"{cmap_key} defines neither robot_radius nor footprint",
                )
            )
        elif inf_rad is not None:
            if inf_rad <= r_rad:
                issues.append(
                    Issue(
                        "error",
                        "INFLATION_TOO_SMALL",
                        f"{cmap_key}: inflation_radius ({inf_rad:.2f}m) <= robot_radius ({r_rad:.2f}m)",
                        hint="Set inflation_radius > robot_radius so the planner leaves clearance around walls.",
                    )
                )
            if min_doorway_m > 0.0 and (2.0 * r_rad) >= min_doorway_m:
                issues.append(
                    Issue(
                        "error",
                        "FOOTPRINT_EXCEEDS_DOORWAY",
                        f"{cmap_key}: robot diameter ({2.0 * r_rad:.2f}m) >= doorway width ({min_doorway_m:.2f}m)",
                    )
                )

    return Nav2AuditReport(params_path=str(path), nodes_found=nodes_found, issues=issues)


def run_live_goal_probe(
    x: float,
    y: float,
    *,
    yaw_deg: float = 0.0,
    frame: str = "map",
    timeout: float = 25.0,
    launcher: list[str] | None = None,
) -> dict[str, Any]:
    """Send a NavigateToPose goal and report structured outcome + diagnosis."""
    half = math.radians(yaw_deg) * 0.5
    qz, qw = math.sin(half), math.cos(half)
    goal_yaml = (
        f"{{pose: {{header: {{frame_id: '{frame}'}}, "
        f"pose: {{position: {{x: {x:.3f}, y: {y:.3f}, z: 0.0}}, "
        f"orientation: {{z: {qz:.5f}, w: {qw:.5f}}}}}}}}}"
    )
    rc, out, err = run_ros2(
        launcher,
        "action",
        "send_goal",
        "/navigate_to_pose",
        "nav2_msgs/action/NavigateToPose",
        goal_yaml,
        "--feedback",
        timeout=timeout,
    )
    combined = (out + "\n" + err).strip()
    status = "SUCCEEDED" if (rc == 0 and "SUCCEEDED" in combined.upper()) else (
        "TIMEOUT" if rc == 124 else (
            "ABORTED" if "ABORTED" in combined.upper() else (
                "REJECTED" if "REJECTED" in combined.upper() else "FAILED"
            )
        )
    )
    recoveries = re.findall(r"number_of_recoveries:\s*(\d+)", combined)
    max_rec = max((int(r) for r in recoveries), default=0)

    diagnosis = "Goal reached cleanly."
    if status == "TIMEOUT":
        diagnosis = f"Goal did not finish within {timeout:.0f}s (check controller speed, stall, or blocked costmap)."
    elif status == "ABORTED":
        diagnosis = (
            f"Nav2 aborted goal after {max_rec} recoveries "
            "(check inflation_radius vs doorway width, TF timeout, or goal inside obstacle)."
        )
    elif status == "REJECTED":
        diagnosis = "Nav2 action server rejected goal (check bt_navigator lifecycle state or frame_id)."
    elif status == "FAILED":
        diagnosis = "Failed to reach /navigate_to_pose action server (is Nav2 running?)."

    return {
        "goal": [x, y, yaw_deg],
        "frame": frame,
        "status": status,
        "recoveries": max_rec,
        "diagnosis": diagnosis,
    }


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="nav2probe",
        description="Static Nav2 YAML auditor and live NavigateToPose failure explainer.",
    )
    ap.add_argument("--version", action="version", version=f"nav2probe {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("audit", help="Audit a Nav2 params YAML file statically")
    p.add_argument("params", help="Path to nav2_params.yaml")
    p.add_argument("--doorway", type=float, default=0.0, help="Optional narrowest doorway width in meters")
    p.add_argument("--json", action="store_true", dest="as_json")

    p = sub.add_parser("run", help="Send a live NavigateToPose test goal and diagnose outcome")
    p.add_argument("x", type=float)
    p.add_argument("y", type=float)
    p.add_argument("--yaw", type=float, default=0.0)
    p.add_argument("--frame", default="map")
    p.add_argument("--timeout", type=float, default=25.0)
    p.add_argument("--launcher", default=None)
    p.add_argument("--json", action="store_true", dest="as_json")

    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.cmd == "audit":
            rep = audit_nav2_params(args.params, min_doorway_m=args.doorway)
            if args.as_json:
                print(json.dumps(rep.to_dict(), indent=2))
            else:
                print(f"=== nav2probe audit: {rep.params_path} | nodes={len(rep.nodes_found)} | issues={rep.issue_count} ===")
                for iss in rep.issues:
                    print(f"  [{iss.severity.upper()}:{iss.kind}] {iss.message}")
                    if iss.hint:
                        print(f"    -> {iss.hint}")
            return 1 if any(i.severity == "error" for i in rep.issues) else 0

        if args.cmd == "run":
            res = run_live_goal_probe(
                args.x,
                args.y,
                yaw_deg=args.yaw,
                frame=args.frame,
                timeout=args.timeout,
                launcher=parse_launcher(args.launcher) or None,
            )
            print(json.dumps(res, indent=2))
            return 0 if res["status"] == "SUCCEEDED" else 1
    except (FileNotFoundError, TypeError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
