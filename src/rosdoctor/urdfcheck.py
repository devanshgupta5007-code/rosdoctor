"""urdfcheck: Static URDF/Xacro physics, visual-collision drift, and ros2_control consistency linter."""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from rosdoctor import __version__
from rosdoctor.common import Issue, parse_launcher


@dataclass
class UrdfReport:
    robot_name: str
    source_path: str
    links: int
    joints: int
    issues: list[Issue] = field(default_factory=list)

    @property
    def issue_count(self) -> int:
        return len(self.issues)

    def to_dict(self) -> dict[str, Any]:
        return {
            "robot_name": self.robot_name,
            "source_path": self.source_path,
            "links": self.links,
            "joints": self.joints,
            "issue_count": self.issue_count,
            "issues": [i.to_dict() for i in self.issues],
        }


def _parse_xyz(el: ET.Element | None) -> tuple[float, float, float]:
    if el is None:
        return (0.0, 0.0, 0.0)
    raw = (el.attrib.get("xyz") or "0 0 0").strip().split()
    vals = [float(x) for x in raw]
    while len(vals) < 3:
        vals.append(0.0)
    return (vals[0], vals[1], vals[2])


def _load_urdf_root(path: Path, launcher: list[str] | None = None) -> ET.Element:
    if "".join(path.suffixes).lower().endswith(".xacro"):
        cmd = [*(launcher or []), "xacro", str(path)]
        if not launcher and shutil.which("xacro") is None:
            raise RuntimeError(
                "urdfcheck: `xacro` not found. Pass --launcher with your ROS 2 env or convert to .urdf."
            )
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0 or not proc.stdout.strip():
            raise RuntimeError(f"urdfcheck: xacro failed ({proc.returncode}): {proc.stderr.strip()}")
        return ET.fromstring(proc.stdout)
    return ET.parse(path).getroot()


def _check_inertia(link_name: str, inertial: ET.Element, issues: list[Issue]) -> None:
    mass_el = inertial.find("mass")
    if mass_el is None or "value" not in mass_el.attrib:
        issues.append(Issue("error", "BAD_INERTIA", f"Link '{link_name}': <inertial> missing <mass value=.../>"))
    else:
        try:
            mass = float(mass_el.attrib["value"])
            if mass <= 0.0:
                issues.append(
                    Issue("error", "BAD_INERTIA", f"Link '{link_name}': mass must be > 0 (got {mass})")
                )
        except ValueError:
            issues.append(Issue("error", "BAD_INERTIA", f"Link '{link_name}': non-numeric mass"))

    ine = inertial.find("inertia")
    if ine is None:
        issues.append(Issue("error", "BAD_INERTIA", f"Link '{link_name}': <inertial> missing <inertia>"))
        return

    try:
        ixx = float(ine.attrib.get("ixx", 0.0))
        iyy = float(ine.attrib.get("iyy", 0.0))
        izz = float(ine.attrib.get("izz", 0.0))
        ixy = float(ine.attrib.get("ixy", 0.0))
        ixz = float(ine.attrib.get("ixz", 0.0))
        iyz = float(ine.attrib.get("iyz", 0.0))
    except ValueError:
        issues.append(Issue("error", "BAD_INERTIA", f"Link '{link_name}': non-numeric inertia attribute"))
        return

    d2 = ixx * iyy - ixy * ixy
    d3 = (
        ixx * (iyy * izz - iyz * iyz)
        - ixy * (ixy * izz - iyz * ixz)
        + ixz * (ixy * iyz - iyy * ixz)
    )
    if ixx <= 0.0 or iyy <= 0.0 or izz <= 0.0 or d2 <= 0.0 or d3 <= 0.0:
        issues.append(
            Issue(
                "error",
                "BAD_INERTIA",
                f"Link '{link_name}': inertia tensor is not positive-definite (ixx={ixx}, iyy={iyy}, izz={izz})",
                hint="Gazebo / bullet / DART physics will explode with non-positive-definite inertia.",
            )
        )
    elif ixx + iyy < izz - 1e-6 or ixx + izz < iyy - 1e-6 or iyy + izz < ixx - 1e-6:
        issues.append(
            Issue(
                "error",
                "BAD_INERTIA",
                f"Link '{link_name}': principal inertias violate triangle inequality (ixx={ixx}, iyy={iyy}, izz={izz})",
            )
        )


def _check_controllers_consistency(
    controllers_path: Path,
    joints_by_name: dict[str, ET.Element],
    links_by_name: dict[str, ET.Element],
    issues: list[Issue],
) -> None:
    data = yaml.safe_load(controllers_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        return

    def _find_params(node: Any) -> list[dict[str, Any]]:
        found: list[dict[str, Any]] = []
        if isinstance(node, dict):
            if "ros__parameters" in node and isinstance(node["ros__parameters"], dict):
                found.append(node["ros__parameters"])
            for v in node.values():
                found.extend(_find_params(v))
        return found

    for params in _find_params(data):
        # Verify referenced joint names exist in URDF
        for key in ("joints", "left_wheel_names", "right_wheel_names"):
            val = params.get(key)
            if isinstance(val, list):
                for jname in val:
                    if str(jname) not in joints_by_name:
                        issues.append(
                            Issue(
                                "error",
                                "CONTROLLER_JOINT_MISSING",
                                f"controllers.yaml '{key}' references unknown URDF joint '{jname}'",
                            )
                        )

        # Verify diff_drive wheel_radius & wheel_separation against URDF geometry
        left_names = params.get("left_wheel_names") or []
        right_names = params.get("right_wheel_names") or []
        cfg_radius = params.get("wheel_radius")
        cfg_sep = params.get("wheel_separation")

        if isinstance(cfg_radius, (int, float)) and (left_names or right_names):
            sample_j = next((joints_by_name[j] for j in (*left_names, *right_names) if j in joints_by_name), None)
            if sample_j is not None:
                child_el = sample_j.find("child")
                cname = child_el.attrib.get("link") if child_el is not None else None
                link_el = links_by_name.get(cname or "")
                if link_el is not None:
                    cyl = link_el.find("collision/geometry/cylinder")
                    if cyl is None:
                        cyl = link_el.find("visual/geometry/cylinder")
                    if cyl is not None and "radius" in cyl.attrib:
                        urdf_r = float(cyl.attrib["radius"])
                        if abs(urdf_r - float(cfg_radius)) > 0.005:
                            issues.append(
                                Issue(
                                    "error",
                                    "WHEEL_RADIUS_MISMATCH",
                                    f"controllers.yaml wheel_radius={cfg_radius}m != URDF wheel cylinder radius={urdf_r}m",
                                    hint="Mismatched wheel_radius causes odometry scale drift.",
                                )
                            )

        if isinstance(cfg_sep, (int, float)) and left_names and right_names:
            lj = joints_by_name.get(str(left_names[0]))
            rj = joints_by_name.get(str(right_names[0]))
            if lj is not None and rj is not None:
                lxyz = _parse_xyz(lj.find("origin"))
                rxyz = _parse_xyz(rj.find("origin"))
                urdf_sep = abs(lxyz[1] - rxyz[1])
                if urdf_sep > 0.01 and abs(urdf_sep - float(cfg_sep)) > 0.02:
                    issues.append(
                        Issue(
                            "error",
                            "WHEEL_SEPARATION_MISMATCH",
                            f"controllers.yaml wheel_separation={cfg_sep}m != URDF lateral spacing={urdf_sep:.3f}m",
                            hint="Mismatched wheel_separation causes angular odometry / turning error.",
                        )
                    )


def audit_urdf(
    urdf_path: str | Path,
    *,
    controllers_path: str | Path | None = None,
    package_dir: str | Path | None = None,
    launcher: list[str] | None = None,
) -> UrdfReport:
    """Audit a .urdf or .urdf.xacro file (plus optional ros2_control controllers.yaml)."""
    path = Path(urdf_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"urdfcheck: file not found: {path}")

    root = _load_urdf_root(path, launcher=launcher)
    robot_name = root.attrib.get("name", path.stem)
    base_dir = path.parent
    pkg_root = Path(package_dir).resolve() if package_dir else None

    issues: list[Issue] = []
    links_by_name: dict[str, ET.Element] = {}
    joints_by_name: dict[str, ET.Element] = {}

    links = root.findall("link")
    joints = root.findall("joint")

    # Track which links are children of movable joints
    movable_children: set[str] = set()
    for j in joints:
        jname = j.attrib.get("name", "<unnamed>")
        jtype = j.attrib.get("type", "")
        if jname in joints_by_name:
            issues.append(Issue("error", "DUPLICATE_JOINT", f"Duplicate joint name: '{jname}'"))
        else:
            joints_by_name[jname] = j

        child_el = j.find("child")
        if child_el is not None and jtype != "fixed":
            movable_children.add(child_el.attrib.get("link", ""))

        if jtype in ("revolute", "prismatic"):
            lim = j.find("limit")
            if lim is None:
                issues.append(Issue("error", "MISSING_LIMIT", f"Joint '{jname}' ({jtype}) missing <limit>"))
            else:
                lo = float(lim.attrib.get("lower", 0.0))
                hi = float(lim.attrib.get("upper", 0.0))
                eff = float(lim.attrib.get("effort", 0.0))
                vel = float(lim.attrib.get("velocity", 0.0))
                if lo >= hi:
                    issues.append(
                        Issue("error", "BAD_LIMIT", f"Joint '{jname}' has lower ({lo}) >= upper ({hi})")
                    )
                if eff <= 0.0 or vel <= 0.0:
                    issues.append(
                        Issue("warn", "BAD_LIMIT", f"Joint '{jname}' has non-positive effort ({eff}) or velocity ({vel})")
                    )

    for link in links:
        lname = link.attrib.get("name", "<unnamed>")
        if lname in links_by_name:
            issues.append(Issue("error", "DUPLICATE_LINK", f"Duplicate link name: '{lname}'"))
        else:
            links_by_name[lname] = link

        inertial = link.find("inertial")
        has_geom = link.find("visual") is not None or link.find("collision") is not None
        if inertial is not None:
            _check_inertia(lname, inertial, issues)
        elif lname in movable_children and has_geom:
            issues.append(
                Issue("warn", "MISSING_INERTIAL", f"Movable link '{lname}' has geometry but no <inertial>")
            )

        # Check visual vs collision origin drift
        vis = link.find("visual")
        col = link.find("collision")
        if vis is not None and col is not None:
            vxyz = _parse_xyz(vis.find("origin"))
            cxyz = _parse_xyz(col.find("origin"))
            drift = math.sqrt(sum((a - b) ** 2 for a, b in zip(vxyz, cxyz)))
            if drift > 0.05:
                issues.append(
                    Issue(
                        "warn",
                        "VISUAL_COLLISION_DRIFT",
                        f"Link '{lname}': visual origin {vxyz} differs from collision origin {cxyz} by {drift:.3f}m",
                    )
                )

        # Check mesh file paths
        for mesh in link.findall(".//mesh"):
            fn = (mesh.attrib.get("filename") or "").strip()
            if not fn:
                continue
            if fn.startswith("file://"):
                fp = Path(fn[7:])
                if not fp.exists():
                    issues.append(Issue("error", "MISSING_MESH", f"Link '{lname}': missing mesh {fp}"))
            elif fn.startswith("package://"):
                if pkg_root is not None:
                    rel = fn[len("package://") :].split("/", 1)
                    if len(rel) == 2 and not (pkg_root / rel[1]).exists():
                        issues.append(
                            Issue("error", "MISSING_MESH", f"Link '{lname}': missing package mesh {fn}")
                        )
            elif not fn.startswith(("http://", "https://", "model://")):
                fp = Path(fn) if Path(fn).is_absolute() else (base_dir / fn)
                if not fp.exists():
                    issues.append(Issue("error", "MISSING_MESH", f"Link '{lname}': missing mesh {fp}"))

    if controllers_path:
        cpath = Path(controllers_path).resolve()
        if not cpath.is_file():
            raise FileNotFoundError(f"urdfcheck: controllers file not found: {cpath}")
        _check_controllers_consistency(cpath, joints_by_name, links_by_name, issues)

    return UrdfReport(
        robot_name=robot_name,
        source_path=str(path),
        links=len(links),
        joints=len(joints),
        issues=issues,
    )


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="urdfcheck",
        description="Static URDF/Xacro physics, mesh, drift, and ros2_control consistency linter.",
    )
    ap.add_argument("--version", action="version", version=f"urdfcheck {__version__}")
    ap.add_argument("target", help="Path to .urdf or .urdf.xacro file")
    ap.add_argument("--controllers", default=None, help="Optional ros2_control controllers.yaml to cross-check")
    ap.add_argument("--package-dir", default=None, help="Optional ROS package root to resolve package:// meshes")
    ap.add_argument("--launcher", default=None, help="Wrapper command prefix for xacro")
    ap.add_argument("--json", action="store_true", dest="as_json", help="Print report as JSON")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        report = audit_urdf(
            args.target,
            controllers_path=args.controllers,
            package_dir=args.package_dir,
            launcher=parse_launcher(args.launcher) or None,
        )
    except (FileNotFoundError, RuntimeError, ET.ParseError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2

    if args.as_json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(
            f"=== urdfcheck: {report.robot_name} ({report.source_path}) "
            f"| links={report.links} | joints={report.joints} | issues={report.issue_count} ==="
        )
        for iss in report.issues:
            print(f"  [{iss.severity.upper()}:{iss.kind}] {iss.message}")
            if iss.hint:
                print(f"    -> {iss.hint}")

    return 1 if any(i.severity == "error" for i in report.issues) else 0


if __name__ == "__main__":
    raise SystemExit(main())
