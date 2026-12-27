"""rosdoctor: Live ROS 2 graph, QoS, use_sim_time, lifecycle, and TF tree auditor."""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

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
    cur_kind = ""
    cur_rel = ""
    cur_dur = ""

    def _flush() -> None:
        if cur_kind in ("PUBLISHER", "SUBSCRIPTION"):
            endpoints.append(
                EndpointQoS(
                    node=cur_node or "<unknown>",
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
            cur_kind = ""
            cur_rel = ""
            cur_dur = ""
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


def parse_tf_echo_edges(text: str) -> list[TFEdge]:
    """Extract (parent -> child) TF edges and rotations from `ros2 topic echo` YAML output."""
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
        else:
            qx, qy, qz, qw = 0.0, 0.0, 0.0, 1.0
        edges.append(TFEdge(parent=parent, child=child, qx=qx, qy=qy, qz=qz, qw=qw))
    return edges


def analyze_tf_edges(edges: list[TFEdge]) -> tuple[list[Issue], dict[str, list[str]], list[str]]:
    """Analyze TF edges for disconnected trees, multiple parents, cycles, and optical-frame bugs."""
    issues: list[Issue] = []
    parents_of: dict[str, set[str]] = defaultdict(set)
    children_of: dict[str, set[str]] = defaultdict(set)
    all_frames: set[str] = set()
    optical_checked: set[str] = set()

    for e in edges:
        all_frames.add(e.parent)
        all_frames.add(e.child)
        parents_of[e.child].add(e.parent)
        children_of[e.parent].add(e.child)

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
        in_stack.remove(node)
        return False

    for f in sorted(all_frames):
        if f not in visited:
            _dfs(f)

    tree = {k: sorted(v) for k, v in sorted(children_of.items())}
    return issues, tree, roots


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
    for topic in topics:
        irc, iout, _ = run_ros2(launcher, "topic", "info", "-v", topic, timeout=5.0)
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
            sim_map: dict[str, bool] = {}
            for node in nodes:
                report.nodes_checked += 1
                prc, pout, _ = run_ros2(launcher, "param", "get", node, "use_sim_time", timeout=3.0)
                if prc == 0:
                    low = pout.lower()
                    if "true" in low:
                        sim_map[node] = True
                    elif "false" in low:
                        sim_map[node] = False
            report.issues.extend(check_sim_time_consistency(sim_map))

    if check_lifecycle:
        lrc, lout, _ = run_ros2(launcher, "lifecycle", "nodes", timeout=4.0)
        if lrc == 0:
            for node in [n.strip() for n in lout.splitlines() if n.strip()]:
                grc, gout, _ = run_ros2(launcher, "lifecycle", "get", node, timeout=3.0)
                if grc == 0 and "active" not in gout.lower():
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
    """Sample /tf_static and /tf and audit TF tree structure."""
    report = DoctorReport(mode="tf")
    _, out_static, _ = run_ros2(launcher, "topic", "echo", "--once", "/tf_static", timeout=4.0)
    _, out_dyn, _ = run_ros2(launcher, "topic", "echo", "--once", "/tf", timeout=4.0)
    edges = parse_tf_echo_edges(out_static + "\n" + out_dyn)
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
    ap.add_argument("--json", action="store_true", dest="as_json", help="Print report as JSON")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    launcher = parse_launcher(args.launcher)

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
        print(json.dumps(report.to_dict(), indent=2))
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
