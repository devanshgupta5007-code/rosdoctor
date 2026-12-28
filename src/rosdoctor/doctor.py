"""rosdoctor: Live ROS 2 graph, QoS, use_sim_time, lifecycle, and TF tree auditor."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import yaml

from rosdoctor import __version__
from rosdoctor.common import Issue, parse_launcher, run_ros2

INTERNAL_TOPICS = {"/rosout", "/parameter_events"}


@dataclass
class EndpointQoS:
    node: str
    kind: str  # "PUBLISHER" | "SUBSCRIPTION"
    reliability: str  # "RELIABLE" | "BEST_EFFORT"
    durability: str  # "VOLATILE" | "TRANSIENT_LOCAL"


def parse_topic_info_verbose(text: str) -> list[EndpointQoS]:
    """Parse `ros2 topic info -v <topic>` output into EndpointQoS entries."""
    endpoints: list[EndpointQoS] = []
    cur_node = ""
    cur_ns = ""
    cur_kind = ""
    cur_rel = ""
    cur_dur = ""

    def _flush() -> None:
        if cur_kind in ("PUBLISHER", "SUBSCRIPTION"):
            name = cur_node or "<unknown>"
            if cur_ns and cur_ns != "/":
                name = f"{cur_ns.rstrip('/')}/{name.lstrip('/')}"
            endpoints.append(
                EndpointQoS(
                    node=name,
                    kind=cur_kind,
                    reliability=cur_rel or "UNKNOWN",
                    durability=cur_dur or "UNKNOWN",
                )
            )

    for line in text.splitlines():
        s = line.strip()
        if s.startswith("Node name:"):
            _flush()
            cur_node = s.split(":", 1)[1].strip()
            cur_ns = ""
            cur_kind = ""
            cur_rel = ""
            cur_dur = ""
        elif s.startswith("Node namespace:"):
            cur_ns = s.split(":", 1)[1].strip()
        elif s.startswith("Endpoint type:"):
            cur_kind = s.split(":", 1)[1].strip().upper()
        elif s.startswith("Reliability:"):
            cur_rel = s.split(":", 1)[1].strip().upper()
        elif s.startswith("Durability:"):
            cur_dur = s.split(":", 1)[1].strip().upper()
    _flush()
    return endpoints


def check_topic_qos(topic: str, endpoints: list[EndpointQoS]) -> list[Issue]:
    """Detect silent QoS incompatibilities between publishers and subscribers on a topic."""
    issues: list[Issue] = []
    pubs = [e for e in endpoints if e.kind == "PUBLISHER"]
    subs = [e for e in endpoints if e.kind == "SUBSCRIPTION"]
    if not pubs or not subs:
        return issues

    for sub in subs:
        for pub in pubs:
            if "BEST_EFFORT" in pub.reliability and "RELIABLE" in sub.reliability:
                issues.append(
                    Issue(
                        severity="error",
                        kind="QOS_RELIABILITY_MISMATCH",
                        message=(
                            f"Topic '{topic}': publisher '{pub.node}' is BEST_EFFORT "
                            f"but subscriber '{sub.node}' requires RELIABLE"
                        ),
                        hint="Switch subscriber QoS to SensorDataQoS / BEST_EFFORT or publisher to RELIABLE.",
                    )
                )
            if "VOLATILE" in pub.durability and "TRANSIENT_LOCAL" in sub.durability:
                issues.append(
                    Issue(
                        severity="error",
                        kind="QOS_DURABILITY_MISMATCH",
                        message=(
                            f"Topic '{topic}': publisher '{pub.node}' is VOLATILE "
                            f"but subscriber '{sub.node}' requires TRANSIENT_LOCAL"
                        ),
                        hint="Set publisher durability to TRANSIENT_LOCAL (e.g. for /map or latched state).",
                    )
                )
    return issues


def check_sim_time_consistency(node_sim_times: dict[str, bool]) -> list[Issue]:
    """Flag mixed use_sim_time settings across active ROS 2 nodes."""
    trues = sorted(n for n, v in node_sim_times.items() if v)
    falses = sorted(n for n, v in node_sim_times.items() if not v)
    if trues and falses:
        return [
            Issue(
                severity="error",
                kind="SIM_TIME_MISMATCH",
                message=(
                    f"Mixed use_sim_time across nodes: True={trues[:5]} vs False={falses[:5]}"
                ),
                hint="Pass use_sim_time:=true (or false) consistently to every node to prevent TF extrapolation errors.",
            )
        ]
    return []


@dataclass
class TFEdge:
    parent: str
    child: str
    qx: float = 0.0
    qy: float = 0.0
    qz: float = 0.0
    qw: float = 1.0
    has_rotation: bool = True


def _is_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def _parse_tf_regex(text: str) -> list[TFEdge]:
    edges: list[TFEdge] = []
    blocks = re.split(r"(?m)^\s*-\s*header:", text)
    for blk in blocks[1:]:
        pm = re.search(r"frame_id:\s*['\"]?([^'\"\n\r]+)", blk)
        cm = re.search(r"child_frame_id:\s*['\"]?([^'\"\n\r]+)", blk)
        if not (pm and cm):
            continue
        parent = pm.group(1).strip()
        child = cm.group(1).strip()
        rot_m = re.search(
            r"rotation:\s*\n\s*x:\s*([-+\deE.]+)\s*\n\s*y:\s*([-+\deE.]+)\s*\n\s*z:\s*([-+\deE.]+)\s*\n\s*w:\s*([-+\deE.]+)",
            blk,
        )
        if rot_m:
            qx, qy, qz, qw = (float(rot_m.group(i)) for i in range(1, 5))
            has_rot = True
        else:
            qx, qy, qz, qw = 0.0, 0.0, 0.0, 1.0
            has_rot = False
        edges.append(
            TFEdge(parent=parent, child=child, qx=qx, qy=qy, qz=qz, qw=qw, has_rotation=has_rot)
        )
    return edges


def parse_tf_echo_edges(text: str) -> list[TFEdge]:
    """Extract (parent -> child) TF edges and rotations from `ros2 topic echo` YAML output."""
    edges: list[TFEdge] = []
    for chunk in re.split(r"(?m)^---\s*$", text):
        if not chunk.strip():
            continue
        parsed_any = False
        try:
            docs = list(yaml.safe_load_all(chunk))
        except yaml.YAMLError:
            edges.extend(_parse_tf_regex(chunk))
            continue
        for doc in docs:
            if not isinstance(doc, dict) or not isinstance(doc.get("transforms"), list):
                continue
            for item in doc["transforms"]:
                if not isinstance(item, dict):
                    continue
                hdr = item.get("header")
                parent = str(hdr.get("frame_id", "")).strip() if isinstance(hdr, dict) else ""
                child = str(item.get("child_frame_id", "")).strip()
                if not (parent and child):
                    continue
                tf = item.get("transform")
                rot = tf.get("rotation") if isinstance(tf, dict) else None
                if (
                    isinstance(rot, dict)
                    and all(_is_num(rot.get(k)) for k in ("x", "y", "z", "w"))
                ):
                    qx, qy, qz, qw = (float(rot[k]) for k in ("x", "y", "z", "w"))
                    has_rot = True
                else:
                    qx, qy, qz, qw = 0.0, 0.0, 0.0, 1.0
                    has_rot = False
                edges.append(
                    TFEdge(parent=parent, child=child, qx=qx, qy=qy, qz=qz, qw=qw, has_rotation=has_rot)
                )
                parsed_any = True
        if not parsed_any:
            edges.extend(_parse_tf_regex(chunk))
    return edges


def analyze_tf_edges(edges: list[TFEdge]) -> tuple[list[Issue], dict[str, list[str]], list[str]]:
    """Analyze TF edges for disconnected trees, multiple parents, cycles, and optical-frame bugs."""
    issues: list[Issue] = []
    parents_of: dict[str, set[str]] = defaultdict(set)
    children_of: dict[str, set[str]] = defaultdict(set)
    all_frames: set[str] = set()
    optical_checked: set[str] = set()
    quat_checked: set[tuple[str, str]] = set()

    for e in edges:
        all_frames.add(e.parent)
        all_frames.add(e.child)
        parents_of[e.child].add(e.parent)
        children_of[e.parent].add(e.child)

        if e.has_rotation:
            norm = math.sqrt(e.qx * e.qx + e.qy * e.qy + e.qz * e.qz + e.qw * e.qw)
            edge_key = (e.parent, e.child)
            if abs(norm - 1.0) > 1e-2 and edge_key not in quat_checked:
                quat_checked.add(edge_key)
                issues.append(
                    Issue(
                        severity="warn",
                        kind="TF_NON_UNIT_QUAT",
                        message=f"Transform '{e.parent}' -> '{e.child}' has non-unit quaternion (norm={norm:.4f})",
                        hint="Normalize quaternion (x, y, z, w) to unit length.",
                    )
                )
            if (
                e.child.endswith("_optical_frame")
                and e.child not in optical_checked
                and abs(e.qx) < 1e-3
                and abs(e.qy) < 1e-3
                and abs(e.qz) < 1e-3
                and abs(abs(e.qw) - 1.0) < 1e-3
            ):
                optical_checked.add(e.child)
                issues.append(
                    Issue(
                        severity="warn",
                        kind="TF_OPTICAL_IDENTITY",
                        message=f"Optical frame '{e.child}' has identity rotation relative to '{e.parent}'",
                        hint="REP-103 optical frames normally rotate (-pi/2, 0, -pi/2) so +Z points forward.",
                    )
                )

    for child, pars in sorted(parents_of.items()):
        if len(pars) > 1:
            issues.append(
                Issue(
                    severity="error",
                    kind="TF_MULTIPLE_PARENTS",
                    message=f"Frame '{child}' has multiple parents: {sorted(pars)}",
                    hint="Ensure only one broadcaster publishes the transform to each child frame.",
                )
            )

    roots = sorted(f for f in all_frames if f not in parents_of)
    if len(roots) > 1:
        issues.append(
            Issue(
                severity="error",
                kind="TF_DISCONNECTED",
                message=f"TF tree is disconnected ({len(roots)} roots): {roots}",
                hint="Check missing static_transform_publisher or robot_state_publisher / odom broadcaster.",
            )
        )

    # Cycle detection via DFS
    visited: set[str] = set()
    in_stack: set[str] = set()

    def _dfs(node: str) -> bool:
        visited.add(node)
        in_stack.add(node)
        try:
            for ch in children_of.get(node, ()):
                if ch in in_stack:
                    issues.append(
                        Issue(
                            severity="error",
                            kind="TF_CYCLE",
                            message=f"Cycle detected in TF tree involving '{node}' -> '{ch}'",
                        )
                    )
                    return True
                if ch not in visited and _dfs(ch):
                    return True
            return False
        finally:
            in_stack.remove(node)

    for f in sorted(all_frames):
        if f not in visited:
            _dfs(f)

    tree = {k: sorted(v) for k, v in sorted(children_of.items())}
    return issues, tree, roots


def tf_tree_to_mermaid(tree: dict[str, list[str]]) -> str:
    """Render a TF adjacency map as a Mermaid flowchart."""
    lines = ["flowchart TD"]
    ids: dict[str, str] = {}
    used: set[str] = set()

    def _nid(frame: str) -> str:
        if frame not in ids:
            base = re.sub(r"[^A-Za-z0-9_]", "_", frame) or "frame"
            cand = base
            idx = 1
            while cand in used:
                idx += 1
                cand = f"{base}_{idx}"
            used.add(cand)
            ids[frame] = cand
        return ids[frame]

    for parent, children in sorted(tree.items()):
        pid = _nid(parent)
        plabel = parent.replace('"', "'")
        for child in children:
            cid = _nid(child)
            clabel = child.replace('"', "'")
            lines.append(f'    {pid}["{plabel}"] --> {cid}["{clabel}"]')
    return "\n".join(lines)


@dataclass
class DoctorReport:
    mode: str
    topics_checked: int = 0
    nodes_checked: int = 0
    tf_roots: list[str] = field(default_factory=list)
    tf_tree: dict[str, list[str]] = field(default_factory=dict)
    issues: list[Issue] = field(default_factory=list)

    @property
    def issue_count(self) -> int:
        return len(self.issues)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "topics_checked": self.topics_checked,
            "nodes_checked": self.nodes_checked,
            "tf_roots": self.tf_roots,
            "tf_tree": self.tf_tree,
            "issue_count": self.issue_count,
            "issues": [i.to_dict() for i in self.issues],
        }


def _parse_sim_time(text: str) -> bool | None:
    m = re.search(r"boolean value is:\s*(true|false)", text, re.IGNORECASE)
    if not m:
        m = re.search(r"\b(true|false)\b", text, re.IGNORECASE)
    if not m:
        return None
    return m.group(1).lower() == "true"


def audit_live_graph(
    launcher: list[str] | None = None,
    *,
    include_dangling: bool = False,
    check_sim_time: bool = True,
    check_lifecycle: bool = True,
) -> DoctorReport:
    """Run live QoS, dangling-topic, use_sim_time, and lifecycle audits against ROS 2."""
    report = DoctorReport(mode="graph")

    rc, out, err = run_ros2(launcher, "topic", "list")
    if rc != 0:
        report.issues.append(
            Issue(
                severity="error",
                kind="ROS2_UNREACHABLE",
                message=f"Failed to query `ros2 topic list`: {err.strip() or f'exit {rc}'}",
                hint="Source your ROS 2 setup.bash or pass --launcher.",
            )
        )
        return report

    topics = [t.strip() for t in out.splitlines() if t.strip() and t.strip() not in INTERNAL_TOPICS]
    with ThreadPoolExecutor(max_workers=8) as pool:
        topic_results = list(
            pool.map(lambda t: run_ros2(launcher, "topic", "info", "-v", t, timeout=5.0), topics)
        )
    for topic, (irc, iout, _) in zip(topics, topic_results):
        if irc != 0:
            continue
        report.topics_checked += 1
        endpoints = parse_topic_info_verbose(iout)
        report.issues.extend(check_topic_qos(topic, endpoints))
        if include_dangling:
            pubs = [e for e in endpoints if e.kind == "PUBLISHER"]
            subs = [e for e in endpoints if e.kind == "SUBSCRIPTION"]
            if subs and not pubs:
                report.issues.append(
                    Issue(
                        severity="warn",
                        kind="DANGLING_SUBSCRIBER",
                        message=f"Topic '{topic}' has {len(subs)} subscriber(s) but 0 publishers",
                    )
                )

    if check_sim_time:
        nrc, nout, _ = run_ros2(launcher, "node", "list")
        if nrc == 0:
            nodes = [n.strip() for n in nout.splitlines() if n.strip()]
            report.nodes_checked = len(nodes)
            with ThreadPoolExecutor(max_workers=8) as pool:
                param_results = list(
                    pool.map(
                        lambda n: run_ros2(launcher, "param", "get", n, "use_sim_time", timeout=3.0),
                        nodes,
                    )
                )
            sim_map: dict[str, bool] = {}
            for node, (prc, pout, _) in zip(nodes, param_results):
                if prc == 0:
                    val = _parse_sim_time(pout)
                    if val is not None:
                        sim_map[node] = val
            report.issues.extend(check_sim_time_consistency(sim_map))
            if any(sim_map.values()) and "/clock" not in topics:
                report.issues.append(
                    Issue(
                        severity="warn",
                        kind="MISSING_CLOCK",
                        message="Nodes have use_sim_time=True, but '/clock' is absent from active topics",
                        hint="Start the simulation clock publisher or set use_sim_time:=false.",
                    )
                )

    if check_lifecycle:
        lrc, lout, _ = run_ros2(launcher, "lifecycle", "nodes", timeout=4.0)
        if lrc == 0:
            lnodes = [n.strip() for n in lout.splitlines() if n.strip()]
            with ThreadPoolExecutor(max_workers=8) as pool:
                lc_results = list(
                    pool.map(lambda n: run_ros2(launcher, "lifecycle", "get", n, timeout=3.0), lnodes)
                )
            for node, (grc, gout, _) in zip(lnodes, lc_results):
                # Word boundary prevents matching "inactive" as active.
                if grc == 0 and not re.search(r"\bactive\b", gout, re.IGNORECASE):
                    report.issues.append(
                        Issue(
                            severity="warn",
                            kind="LIFECYCLE_NOT_ACTIVE",
                            message=f"Lifecycle node '{node}' is not active: {gout.strip()}",
                            hint=f"Run `ros2 lifecycle set {node} configure` then `activate`.",
                        )
                    )

    return report


def audit_live_tf(launcher: list[str] | None = None) -> DoctorReport:
    """Sample /tf_static and /tf over a short window and audit TF tree structure."""
    report = DoctorReport(mode="tf")
    # Collect for ~1.5s instead of --once so multiple broadcasters are captured.
    _, out_static, _ = run_ros2(
        launcher, "topic", "echo", "--qos-durability", "transient_local", "/tf_static", timeout=1.5
    )
    _, out_dyn, _ = run_ros2(launcher, "topic", "echo", "/tf", timeout=1.5)
    edges = parse_tf_echo_edges(out_static + "\n---\n" + out_dyn)
    if not edges:
        report.issues.append(
            Issue(
                severity="warn",
                kind="NO_TF_DATA",
                message="No transforms received on /tf or /tf_static within timeout",
            )
        )
        return report

    issues, tree, roots = analyze_tf_edges(edges)
    report.tf_roots = roots
    report.tf_tree = tree
    report.issues.extend(issues)
    return report


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="rosdoctor",
        description="Live ROS 2 graph, QoS, use_sim_time, lifecycle, and TF tree auditor.",
    )
    ap.add_argument("--version", action="version", version=f"rosdoctor {__version__}")
    ap.add_argument(
        "mode",
        nargs="?",
        default="all",
        choices=("all", "graph", "tf"),
        help="Audit mode: all (default), graph (QoS/sim_time/lifecycle), or tf",
    )
    ap.add_argument("--launcher", default=None, help="Wrapper command prefix for ros2")
    ap.add_argument("--dangling", action="store_true", help="Also warn on topics with subscribers but no publishers")
    ap.add_argument("--no-sim-time", action="store_true", help="Skip use_sim_time consistency check")
    ap.add_argument("--no-lifecycle", action="store_true", help="Skip lifecycle node state check")
    ap.add_argument("--tf-mermaid", action="store_true", help="Output TF tree as a Mermaid flowchart")
    ap.add_argument("--json", action="store_true", dest="as_json", help="Print report as JSON")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        launcher = parse_launcher(args.launcher)
    except ValueError as exc:
        print(f"rosdoctor: invalid --launcher: {exc}", file=sys.stderr)
        return 2

    if args.mode == "graph":
        report = audit_live_graph(
            launcher or None,
            include_dangling=args.dangling,
            check_sim_time=not args.no_sim_time,
            check_lifecycle=not args.no_lifecycle,
        )
    elif args.mode == "tf":
        report = audit_live_tf(launcher or None)
    else:
        g_rep = audit_live_graph(
            launcher or None,
            include_dangling=args.dangling,
            check_sim_time=not args.no_sim_time,
            check_lifecycle=not args.no_lifecycle,
        )
        if any(i.kind == "ROS2_UNREACHABLE" for i in g_rep.issues):
            tf_rep = DoctorReport(mode="tf")
        else:
            tf_rep = audit_live_tf(launcher or None)
        report = DoctorReport(
            mode="all",
            topics_checked=g_rep.topics_checked,
            nodes_checked=g_rep.nodes_checked,
            tf_roots=tf_rep.tf_roots,
            tf_tree=tf_rep.tf_tree,
            issues=g_rep.issues + tf_rep.issues,
        )

    if args.as_json:
        payload = report.to_dict()
        if args.tf_mermaid:
            payload["tf_mermaid"] = tf_tree_to_mermaid(report.tf_tree)
        print(json.dumps(payload, indent=2))
    elif args.tf_mermaid:
        print(tf_tree_to_mermaid(report.tf_tree))
    else:
        print(
            f"=== rosdoctor ({report.mode}) | topics={report.topics_checked} "
            f"| nodes={report.nodes_checked} | tf_roots={report.tf_roots} "
            f"| issues={report.issue_count} ==="
        )
        for iss in report.issues:
            print(f"  [{iss.severity.upper()}:{iss.kind}] {iss.message}")
            if iss.hint:
                print(f"    -> {iss.hint}")

    return 1 if any(i.severity == "error" for i in report.issues) else 0


if __name__ == "__main__":
    raise SystemExit(main())
