"""urdfcheck: Static URDF/Xacro physics, visual-collision drift, and ros2_control consistency linter."""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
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


def _parse_vec3(
    el: ET.Element | None,
    attr: str = "xyz",
    *,
    issues: list[Issue] | None = None,
    ctx: str = "",
) -> tuple[float, float, float]:
    if el is None:
        return (0.0, 0.0, 0.0)
    raw = (el.attrib.get(attr) or "0 0 0").strip().split()
    try:
        vals = [float(x) for x in raw]
    except ValueError:
        if issues is not None:
            issues.append(Issue("error", "BAD_ORIGIN", f"{ctx}: non-numeric {attr} '{el.attrib.get(attr)}'"))
        return (0.0, 0.0, 0.0)
    if not all(math.isfinite(v) for v in vals):
        if issues is not None:
            issues.append(Issue("error", "BAD_ORIGIN", f"{ctx}: non-finite {attr} '{el.attrib.get(attr)}'"))
        return (0.0, 0.0, 0.0)
    while len(vals) < 3:
        vals.append(0.0)
    return (vals[0], vals[1], vals[2])


def _parse_xyz(el: ET.Element | None) -> tuple[float, float, float]:
    return _parse_vec3(el, "xyz")


def _origin_matrix(el: ET.Element | None) -> np.ndarray:
    x, y, z = _parse_vec3(el, "xyz")
    rr, pp, yy = _parse_vec3(el, "rpy")
    cr, sr = math.cos(rr), math.sin(rr)
    cp, sp = math.cos(pp), math.sin(pp)
    cy, sy = math.cos(yy), math.sin(yy)
    # URDF fixed-axis roll-pitch-yaw equals Rz(yaw) * Ry(pitch) * Rx(roll).
    mat = np.eye(4, dtype=float)
    mat[:3, :3] = [
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ]
    mat[:3, 3] = [x, y, z]
    return mat


def _link_pose_from_root(
    link_name: str,
    parent_joint_of: dict[str, ET.Element],
) -> tuple[str, np.ndarray]:
    cur = link_name
    transform = np.eye(4, dtype=float)
    seen: set[str] = set()
    while cur in parent_joint_of and cur not in seen:
        seen.add(cur)
        j = parent_joint_of[cur]
        parent_el = j.find("parent")
        parent_name = parent_el.attrib.get("link", "") if parent_el is not None else ""
        if not parent_name:
            break
        transform = _origin_matrix(j.find("origin")) @ transform
        cur = parent_name
    return cur, transform


def _load_urdf_root(path: Path, launcher: list[str] | None = None) -> ET.Element:
    if "".join(path.suffixes).lower().endswith(".xacro"):
        cmd = [*(launcher or []), "xacro", str(path)]
        if not launcher and shutil.which("xacro") is None:
            raise RuntimeError(
                "urdfcheck: `xacro` not found. Pass --launcher with your ROS 2 env or convert to .urdf."
            )
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=30.0)
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"urdfcheck: xacro timed out after 30.0s: {' '.join(cmd)}") from exc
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
            if not math.isfinite(mass) or mass <= 0.0:
                issues.append(
                    Issue("error", "BAD_INERTIA", f"Link '{link_name}': mass must be finite and > 0 (got {mass})")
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

    if not all(math.isfinite(v) for v in (ixx, iyy, izz, ixy, ixz, iyz)):
        issues.append(
            Issue("error", "BAD_INERTIA", f"Link '{link_name}': inertia tensor contains non-finite value")
        )
        return

    tensor = np.array([[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]], dtype=float)
    e0, e1, e2 = np.linalg.eigvalsh(tensor)
    if e0 <= 0.0:
        issues.append(
            Issue(
                "error",
                "BAD_INERTIA",
                f"Link '{link_name}': inertia tensor is not positive-definite (min eigenvalue={e0:.4g})",
                hint="Gazebo / bullet / DART physics will explode with non-positive-definite inertia.",
            )
        )
    elif e0 + e1 < e2 - 1e-6:
        issues.append(
            Issue(
                "error",
                "BAD_INERTIA",
                f"Link '{link_name}': principal inertias violate triangle inequality "
                f"(eigenvalues={e0:.4g}, {e1:.4g}, {e2:.4g})",
            )
        )


def _check_controllers_consistency(
    controllers_path: Path,
    joints_by_name: dict[str, ET.Element],
    links_by_name: dict[str, ET.Element],
    parent_joint_of: dict[str, ET.Element],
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

        raw_left = params.get("left_wheel_names")
        raw_right = params.get("right_wheel_names")
        left_names = [str(x) for x in raw_left] if isinstance(raw_left, list) else []
        right_names = [str(x) for x in raw_right] if isinstance(raw_right, list) else []
        cfg_radius = params.get("wheel_radius")
        cfg_sep = params.get("wheel_separation")

        if isinstance(cfg_radius, (int, float)) and not isinstance(cfg_radius, bool) and (left_names or right_names):
            for jname in (*left_names, *right_names):
                wj = joints_by_name.get(jname)
                if wj is None:
                    continue
                child_el = wj.find("child")
                cname = child_el.attrib.get("link") if child_el is not None else None
                link_el = links_by_name.get(cname or "")
                if link_el is None:
                    continue
                cyl = link_el.find("collision/geometry/cylinder")
                if cyl is None:
                    cyl = link_el.find("visual/geometry/cylinder")
                if cyl is not None and "radius" in cyl.attrib:
                    try:
                        urdf_r = float(cyl.attrib["radius"])
                    except ValueError:
                        issues.append(
                            Issue(
                                "error",
                                "BAD_GEOMETRY",
                                f"Link '{cname}': non-numeric cylinder radius '{cyl.attrib['radius']}'",
                            )
                        )
                        continue
                    if not math.isfinite(urdf_r):
                        issues.append(
                            Issue(
                                "error",
                                "BAD_GEOMETRY",
                                f"Link '{cname}': non-finite cylinder radius '{cyl.attrib['radius']}'",
                            )
                        )
                        continue
                    if abs(urdf_r - float(cfg_radius)) > 0.005:
                        issues.append(
                            Issue(
                                "error",
                                "WHEEL_RADIUS_MISMATCH",
                                f"controllers.yaml wheel_radius={cfg_radius}m != URDF wheel '{jname}' cylinder radius={urdf_r}m",
                                hint="Mismatched wheel_radius causes odometry scale drift.",
                            )
                        )

        if isinstance(cfg_sep, (int, float)) and not isinstance(cfg_sep, bool) and left_names and right_names:
            lj = joints_by_name.get(left_names[0])
            rj = joints_by_name.get(right_names[0])
            if lj is not None and rj is not None:
                lc = lj.find("child")
                rc = rj.find("child")
                lname = lc.attrib.get("link", "") if lc is not None else ""
                rname = rc.attrib.get("link", "") if rc is not None else ""
                l_root, l_mat = _link_pose_from_root(lname, parent_joint_of)
                r_root, r_mat = _link_pose_from_root(rname, parent_joint_of)
                if l_root == r_root:
                    urdf_sep = abs(float(l_mat[1, 3]) - float(r_mat[1, 3]))
                    if urdf_sep > 0.01 and abs(urdf_sep - float(cfg_sep)) > 0.02:
                        issues.append(
                            Issue(
                                "error",
                                "WHEEL_SEPARATION_MISMATCH",
                                f"controllers.yaml wheel_separation={cfg_sep}m != URDF lateral spacing={urdf_sep:.3f}m",
                                hint="Mismatched wheel_separation causes angular odometry / turning error.",
                            )
                        )


def _rpy_drift(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return math.sqrt(sum(math.atan2(math.sin(x - y), math.cos(x - y)) ** 2 for x, y in zip(a, b)))


def _resolve_package_mesh(pkg: str, rel: str, pkg_root: Path | None) -> Path | None:
    if pkg_root is not None:
        if pkg_root.name == pkg:
            return pkg_root / rel
        if (pkg_root / pkg).is_dir():
            return pkg_root / pkg / rel
        return None
    ament = os.environ.get("AMENT_PREFIX_PATH", "")
    for prefix in (p for p in ament.split(os.pathsep) if p):
        share_pkg = Path(prefix) / "share" / pkg
        if share_pkg.is_dir():
            return share_pkg / rel
    return None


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
    parent_joint_of: dict[str, ET.Element] = {}
    parents_of: dict[str, list[str]] = defaultdict(list)
    children_of: dict[str, list[str]] = defaultdict(list)

    links = root.findall("link")
    joints = root.findall("joint")

    for link in links:
        lname = link.attrib.get("name", "<unnamed>")
        if lname in links_by_name:
            issues.append(Issue("error", "DUPLICATE_LINK", f"Duplicate link name: '{lname}'"))
        else:
            links_by_name[lname] = link

    movable_children: set[str] = set()
    for j in joints:
        jname = j.attrib.get("name", "<unnamed>")
        jtype = j.attrib.get("type", "")
        if jname in joints_by_name:
            issues.append(Issue("error", "DUPLICATE_JOINT", f"Duplicate joint name: '{jname}'"))
        else:
            joints_by_name[jname] = j

        _parse_vec3(j.find("origin"), "xyz", issues=issues, ctx=f"Joint '{jname}'")
        _parse_vec3(j.find("origin"), "rpy", issues=issues, ctx=f"Joint '{jname}'")

        parent_el = j.find("parent")
        child_el = j.find("child")
        pname = parent_el.attrib.get("link", "") if parent_el is not None else ""
        cname = child_el.attrib.get("link", "") if child_el is not None else ""
        if pname and pname not in links_by_name:
            issues.append(Issue("error", "MISSING_LINK", f"Joint '{jname}' references missing parent link '{pname}'"))
        if cname and cname not in links_by_name:
            issues.append(Issue("error", "MISSING_LINK", f"Joint '{jname}' references missing child link '{cname}'"))
        if pname and cname:
            parents_of[cname].append(pname)
            children_of[pname].append(cname)
            parent_joint_of.setdefault(cname, j)
        if cname and jtype != "fixed":
            movable_children.add(cname)

        if jtype in ("revolute", "prismatic"):
            lim = j.find("limit")
            if lim is None:
                issues.append(Issue("error", "MISSING_LIMIT", f"Joint '{jname}' ({jtype}) missing <limit>"))
            else:
                try:
                    lo = float(lim.attrib.get("lower", 0.0))
                    hi = float(lim.attrib.get("upper", 0.0))
                    eff = float(lim.attrib.get("effort", 0.0))
                    vel = float(lim.attrib.get("velocity", 0.0))
                except ValueError:
                    issues.append(Issue("error", "BAD_LIMIT", f"Joint '{jname}' has non-numeric <limit> attribute"))
                else:
                    if not all(math.isfinite(v) for v in (lo, hi, eff, vel)):
                        issues.append(Issue("error", "BAD_LIMIT", f"Joint '{jname}' has non-finite <limit> attribute"))
                    else:
                        if lo >= hi:
                            issues.append(
                                Issue("error", "BAD_LIMIT", f"Joint '{jname}' has lower ({lo}) >= upper ({hi})")
                            )
                        if eff <= 0.0 or vel <= 0.0:
                            issues.append(
                                Issue(
                                    "warn",
                                    "BAD_LIMIT",
                                    f"Joint '{jname}' has non-positive effort ({eff}) or velocity ({vel})",
                                )
                            )

    for cname, pars in sorted(parents_of.items()):
        if len(pars) > 1:
            issues.append(
                Issue("error", "MULTIPLE_PARENTS", f"Link '{cname}' has multiple parent links: {sorted(pars)}")
            )

    roots = sorted(lname for lname in links_by_name if lname not in parents_of)
    if len(roots) > 1:
        issues.append(Issue("error", "MULTIPLE_ROOTS", f"URDF has {len(roots)} root links: {roots}"))

    visited: set[str] = set()
    in_stack: set[str] = set()

    def _dfs(node: str) -> bool:
        visited.add(node)
        in_stack.add(node)
        try:
            for ch in children_of.get(node, ()):
                if ch in in_stack:
                    issues.append(
                        Issue("error", "KINEMATIC_CYCLE", f"Kinematic cycle detected: '{node}' -> '{ch}'")
                    )
                    return True
                if ch not in visited and _dfs(ch):
                    return True
            return False
        finally:
            in_stack.remove(node)

    for lname in sorted(links_by_name):
        if lname not in visited:
            _dfs(lname)

    for link in links:
        lname = link.attrib.get("name", "<unnamed>")
        inertial = link.find("inertial")
        has_geom = link.find("visual") is not None or link.find("collision") is not None
        if inertial is not None:
            _check_inertia(lname, inertial, issues)
        elif lname in movable_children and has_geom:
            issues.append(
                Issue("warn", "MISSING_INERTIAL", f"Movable link '{lname}' has geometry but no <inertial>")
            )

        vis_list = link.findall("visual")
        col_list = link.findall("collision")
        if vis_list and col_list:
            best_pair: tuple[float, float, tuple[float, float, float], tuple[float, float, float]] | None = None
            for vis in vis_list:
                vo = vis.find("origin")
                vxyz = _parse_vec3(vo, "xyz", issues=issues, ctx=f"Link '{lname}' visual")
                vrpy = _parse_vec3(vo, "rpy", issues=issues, ctx=f"Link '{lname}' visual")
                for col in col_list:
                    co = col.find("origin")
                    cxyz = _parse_vec3(co, "xyz", issues=issues, ctx=f"Link '{lname}' collision")
                    crpy = _parse_vec3(co, "rpy", issues=issues, ctx=f"Link '{lname}' collision")
                    pdrift = math.sqrt(sum((a - b) ** 2 for a, b in zip(vxyz, cxyz)))
                    rdrift = _rpy_drift(vrpy, crpy)
                    if best_pair is None or pdrift < best_pair[0]:
                        best_pair = (pdrift, rdrift, vxyz, cxyz)
            if best_pair is not None:
                pdrift, rdrift, vxyz, cxyz = best_pair
                if pdrift > 0.05 or rdrift > 0.15:
                    issues.append(
                        Issue(
                            "warn",
                            "VISUAL_COLLISION_DRIFT",
                            f"Link '{lname}': visual {vxyz} differs from collision {cxyz} "
                            f"(pos={pdrift:.3f}m, rot={rdrift:.3f}rad)",
                        )
                    )

        for mesh in link.findall(".//mesh"):
            fn = (mesh.attrib.get("filename") or "").strip()
            if not fn:
                continue
            if fn.startswith("file://"):
                fp = Path(fn[7:])
                if not fp.exists():
                    issues.append(Issue("error", "MISSING_MESH", f"Link '{lname}': missing mesh {fp}"))
            elif fn.startswith("package://"):
                rel = fn[len("package://") :].split("/", 1)
                if len(rel) == 2:
                    resolved = _resolve_package_mesh(rel[0], rel[1], pkg_root)
                    if resolved is not None and not resolved.exists():
                        issues.append(
                            Issue("error", "MISSING_MESH", f"Link '{lname}': missing package mesh {fn}")
                        )
            elif not fn.startswith(("http://", "https://", "model://")):
                fp = Path(fn) if Path(fn).is_absolute() else (base_dir / fn)
                if not fp.exists():
                    issues.append(Issue("error", "MISSING_MESH", f"Link '{lname}': missing mesh {fp}"))

    for rc_joint in root.findall(".//ros2_control/joint"):
        jname = rc_joint.attrib.get("name", "")
        if jname and jname not in joints_by_name:
            issues.append(
                Issue(
                    "error",
                    "ROS2_CONTROL_JOINT_MISSING",
                    f"<ros2_control> references unknown URDF joint '{jname}'",
                )
            )

    if controllers_path:
        cpath = Path(controllers_path).resolve()
        if not cpath.is_file():
            raise FileNotFoundError(f"urdfcheck: controllers file not found: {cpath}")
        _check_controllers_consistency(cpath, joints_by_name, links_by_name, parent_joint_of, issues)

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
    except (FileNotFoundError, RuntimeError, ET.ParseError, ValueError, yaml.YAMLError) as exc:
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
