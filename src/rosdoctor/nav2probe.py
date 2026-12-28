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


def _is_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _point_to_seg_dist(ax: float, ay: float, bx: float, by: float) -> float:
    dx, dy = bx - ax, by - ay
    denom = dx * dx + dy * dy
    t = 0.0 if denom == 0.0 else max(0.0, min(1.0, -(ax * dx + ay * dy) / denom))
    return math.hypot(ax + t * dx, ay + t * dy)


def _footprint_metrics(costmap_params: dict[str, Any]) -> tuple[float, float] | None:
    """Return (inscribed_radius, min_width) for robot_radius or polygon footprint."""
    raw_r = costmap_params.get("robot_radius")
    if _is_num(raw_r):
        r = float(raw_r)
        return r, 2.0 * r

    fp = costmap_params.get("footprint")
    pts_raw: Any = None
    if isinstance(fp, list):
        pts_raw = fp
    elif isinstance(fp, str) and fp.strip().startswith("["):
        try:
            pts_raw = yaml.safe_load(fp)
        except yaml.YAMLError:
            return None
    if not isinstance(pts_raw, list) or not pts_raw:
        return None

    pts: list[tuple[float, float]] = []
    for p in pts_raw:
        if isinstance(p, (list, tuple)) and len(p) >= 2 and _is_num(p[0]) and _is_num(p[1]):
            pts.append((float(p[0]), float(p[1])))
    if not pts:
        return None

    raw_pad = costmap_params.get("footprint_padding", 0.0)
    pad = float(raw_pad) if _is_num(raw_pad) else 0.0
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    min_width = min(max(xs) - min(xs), max(ys) - min(ys)) + 2.0 * pad
    if len(pts) == 1:
        inscribed = math.hypot(pts[0][0], pts[0][1]) + pad
    else:
        n = len(pts)
        inscribed = min(
            _point_to_seg_dist(pts[i][0], pts[i][1], pts[(i + 1) % n][0], pts[(i + 1) % n][1])
            for i in range(n)
        ) + pad
    return inscribed, min_width


def _extract_robot_radius(costmap_params: dict[str, Any]) -> float | None:
    metrics = _footprint_metrics(costmap_params)
    return metrics[0] if metrics is not None else None


def _find_inflation_radius(costmap_params: dict[str, Any]) -> float | None:
    plugins = costmap_params.get("plugins")
    active_plugins = {str(p) for p in plugins} if isinstance(plugins, list) else None
    for k, v in costmap_params.items():
        if isinstance(v, dict) and "inflation_radius" in v:
            if active_plugins is not None and k not in active_plugins:
                continue
            val = v["inflation_radius"]
            if _is_num(val):
                return float(val)
        if k == "inflation_radius" and _is_num(v):
            return float(v)
    return None


def _find_costmaps(node: Any, prefix: str = "") -> list[tuple[str, dict[str, Any]]]:
    found: list[tuple[str, dict[str, Any]]] = []
    if not isinstance(node, dict):
        return found
    for k, v in node.items():
        if not isinstance(v, dict):
            continue
        label = f"{prefix}/{k}" if prefix else str(k)
        if k in ("local_costmap", "global_costmap"):
            inner = v.get(k) if isinstance(v.get(k), dict) else v
            cparams = inner.get("ros__parameters") if isinstance(inner, dict) else None
            if isinstance(cparams, dict):
                found.append((label, cparams))
                continue
        found.extend(_find_costmaps(v, label))
    return found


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

    # 3. Inspect local_costmap and global_costmap (including namespaced YAMLs)
    for cmap_label, cparams in _find_costmaps(raw):
        plugins = cparams.get("plugins")
        if isinstance(plugins, list):
            for pname in plugins:
                if not isinstance(cparams.get(pname), dict):
                    issues.append(
                        Issue(
                            "warn",
                            "MISSING_PLUGIN_CONFIG",
                            f"{cmap_label}: plugin '{pname}' listed in plugins but has no config block",
                        )
                    )

        metrics = _footprint_metrics(cparams)
        inf_rad = _find_inflation_radius(cparams)
        if metrics is None:
            issues.append(
                Issue(
                    "warn",
                    "MISSING_FOOTPRINT",
                    f"{cmap_label} defines neither robot_radius nor footprint",
                )
            )
            continue

        r_rad, min_width = metrics
        if inf_rad is not None and inf_rad <= r_rad:
            issues.append(
                Issue(
                    "error",
                    "INFLATION_TOO_SMALL",
                    f"{cmap_label}: inflation_radius ({inf_rad:.2f}m) <= inscribed radius ({r_rad:.2f}m)",
                    hint="Set inflation_radius > inscribed radius so the planner leaves clearance around walls.",
                )
            )
        if min_doorway_m > 0.0 and min_width >= min_doorway_m:
            issues.append(
                Issue(
                    "error",
                    "FOOTPRINT_EXCEEDS_DOORWAY",
                    f"{cmap_label}: robot width ({min_width:.2f}m) >= doorway width ({min_doorway_m:.2f}m)",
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
    goal_obj = {
        "pose": {
            "header": {"frame_id": frame},
            "pose": {
                "position": {"x": round(x, 3), "y": round(y, 3), "z": 0.0},
                "orientation": {"z": round(qz, 5), "w": round(qw, 5)},
            },
        }
    }
    goal_yaml = yaml.safe_dump(goal_obj, default_flow_style=True, sort_keys=False).strip()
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
    upper = combined.upper()
    if rc == 0 and "SUCCEEDED" in upper:
        status = "SUCCEEDED"
    elif rc == 124:
        status = "TIMEOUT"
        # Best-effort cancel so the robot does not keep driving after timeout.
        run_ros2(
            launcher,
            "service",
            "call",
            "/navigate_to_pose/_action/cancel_goal",
            "action_msgs/srv/CancelGoal",
            "{}",
            timeout=3.0,
        )
    elif "CANCELED" in upper or "CANCELLED" in upper:
        status = "CANCELED"
    elif "ABORTED" in upper:
        status = "ABORTED"
    elif "REJECTED" in upper:
        status = "REJECTED"
    else:
        status = "FAILED"

    recoveries = re.findall(r"number_of_recoveries:\s*(\d+)", combined)
    max_rec = max((int(r) for r in recoveries), default=0)

    diagnosis = "Goal reached cleanly."
    if status == "TIMEOUT":
        diagnosis = f"Goal did not finish within {timeout:.0f}s (check controller speed, stall, or blocked costmap)."
    elif status == "CANCELED":
        diagnosis = "Goal was canceled before completion."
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
            if args.as_json:
                print(json.dumps(res, indent=2))
            else:
                print(
                    f"=== nav2probe run: status={res['status']} | goal={res['goal']} ({res['frame']}) "
                    f"| recoveries={res['recoveries']} ==="
                )
                print(f"  -> {res['diagnosis']}")
            return 0 if res["status"] == "SUCCEEDED" else 1
    except (FileNotFoundError, TypeError, ValueError, yaml.YAMLError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
