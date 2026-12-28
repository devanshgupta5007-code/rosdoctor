"""Zero-extra-dependency stdio MCP server exposing rosdoctor, bagprobe, urdfcheck, and nav2probe."""

from __future__ import annotations

import argparse
import base64
import json
import sys
from pathlib import Path
from typing import Any

from rosdoctor import __version__
from rosdoctor.bagprobe import inspect_bag, plot_bag_summary, slice_bag_topic
from rosdoctor.common import parse_launcher
from rosdoctor.doctor import DoctorReport, audit_live_graph, audit_live_tf
from rosdoctor.nav2probe import audit_nav2_params, run_live_goal_probe
from rosdoctor.urdfcheck import audit_urdf

PROTOCOL_VERSION = "2024-11-05"

TOOLS: list[dict[str, Any]] = [
    {
        "name": "rosdoctor_all",
        "description": "Run both live ROS 2 graph and TF tree audits (short-circuits TF if ROS 2 is unreachable).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "launcher": {"type": "string"},
                "dangling": {"type": "boolean", "default": False},
                "no_sim_time": {"type": "boolean", "default": False},
                "no_lifecycle": {"type": "boolean", "default": False},
            },
        },
    },
    {
        "name": "rosdoctor_graph",
        "description": "Audit a live ROS 2 graph for QoS reliability/durability mismatches, mixed use_sim_time, and inactive lifecycle nodes.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "launcher": {"type": "string"},
                "dangling": {"type": "boolean", "default": False},
                "no_sim_time": {"type": "boolean", "default": False},
                "no_lifecycle": {"type": "boolean", "default": False},
            },
        },
    },
    {
        "name": "rosdoctor_tf",
        "description": "Sample /tf and /tf_static to detect disconnected TF trees, multiple parents, cycles, and optical-frame axis bugs.",
        "inputSchema": {
            "type": "object",
            "properties": {"launcher": {"type": "string"}},
        },
    },
    {
        "name": "urdfcheck_audit",
        "description": "Audit a .urdf or .urdf.xacro file for bad inertials, missing meshes, visual-collision drift, joint limit bugs, and ros2_control mismatches.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "target": {"type": "string"},
                "controllers": {"type": "string"},
                "package_dir": {"type": "string"},
                "launcher": {"type": "string"},
            },
            "required": ["target"],
        },
    },
    {
        "name": "bagprobe_info",
        "description": "Summarize rosbag2 duration, topics, message counts, rates, and max gaps without running anomaly detection.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "bag": {"type": "string"},
            },
            "required": ["bag"],
        },
    },
    {
        "name": "bagprobe_anomalies",
        "description": "Scan a rosbag2 (.mcap or .db3) for topic dropouts, timestamp jumps, cmd_vel vs odom stalls, IMU tilt flips, and diagnostic errors.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "bag": {"type": "string"},
                "max_tilt": {"type": "number", "default": 55.0},
                "stall_sec": {"type": "number", "default": 2.0},
            },
            "required": ["bag"],
        },
    },
    {
        "name": "bagprobe_slice",
        "description": "Extract compact JSON samples from a rosbag2 topic within a time window.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "bag": {"type": "string"},
                "topic": {"type": "string"},
                "start": {"type": "number", "default": 0.0},
                "end": {"type": "number"},
                "max_samples": {"type": "integer", "default": 30},
            },
            "required": ["bag", "topic"],
        },
    },
    {
        "name": "bagprobe_plot",
        "description": "Render a 2-panel diagnostic PNG (cmd_vel vs odom speed and XY trajectory) from a rosbag2.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "bag": {"type": "string"},
                "out": {"type": "string"},
                "return_image": {"type": "boolean", "default": False},
            },
            "required": ["bag", "out"],
        },
    },
    {
        "name": "nav2probe_audit",
        "description": "Audit a Nav2 params YAML file for mixed use_sim_time, conflicting base frames, and inflation/footprint clearance bugs.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "params": {"type": "string"},
                "doorway": {"type": "number", "default": 0.0},
            },
            "required": ["params"],
        },
    },
    {
        "name": "nav2probe_run",
        "description": "Send a live NavigateToPose test goal and return structured outcome, recovery count, and failure diagnosis.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "x": {"type": "number"},
                "y": {"type": "number"},
                "yaw": {"type": "number", "default": 0.0},
                "frame": {"type": "string", "default": "map"},
                "timeout": {"type": "number", "default": 25.0},
                "launcher": {"type": "string"},
            },
            "required": ["x", "y"],
        },
    },
]


def dispatch_tool(name: str, args: dict[str, Any]) -> dict[str, Any]:
    launcher = parse_launcher(args.get("launcher")) or None

    if name == "rosdoctor_all":
        g_rep = audit_live_graph(
            launcher,
            include_dangling=bool(args.get("dangling", False)),
            check_sim_time=not bool(args.get("no_sim_time", False)),
            check_lifecycle=not bool(args.get("no_lifecycle", False)),
        )
        tf_rep = (
            DoctorReport(mode="tf")
            if any(i.kind == "ROS2_UNREACHABLE" for i in g_rep.issues)
            else audit_live_tf(launcher)
        )
        res = DoctorReport(
            mode="all",
            topics_checked=g_rep.topics_checked,
            nodes_checked=g_rep.nodes_checked,
            tf_roots=tf_rep.tf_roots,
            tf_tree=tf_rep.tf_tree,
            issues=g_rep.issues + tf_rep.issues,
        ).to_dict()
    elif name == "rosdoctor_graph":
        res = audit_live_graph(
            launcher,
            include_dangling=bool(args.get("dangling", False)),
            check_sim_time=not bool(args.get("no_sim_time", False)),
            check_lifecycle=not bool(args.get("no_lifecycle", False)),
        ).to_dict()
    elif name == "rosdoctor_tf":
        res = audit_live_tf(launcher).to_dict()
    elif name == "urdfcheck_audit":
        res = audit_urdf(
            str(args["target"]),
            controllers_path=args.get("controllers"),
            package_dir=args.get("package_dir"),
            launcher=launcher,
        ).to_dict()
    elif name == "bagprobe_info":
        res = inspect_bag(str(args["bag"]), detect_anomalies=False).to_dict()
    elif name == "bagprobe_anomalies":
        res = inspect_bag(
            str(args["bag"]),
            detect_anomalies=True,
            max_tilt_deg=float(args.get("max_tilt", 55.0)),
            stall_window_s=float(args.get("stall_sec", 2.0)),
        ).to_dict()
    elif name == "bagprobe_slice":
        res = slice_bag_topic(
            str(args["bag"]),
            str(args["topic"]),
            start_s=float(args.get("start", 0.0)),
            end_s=float(args["end"]) if args.get("end") is not None else None,
            max_samples=int(args.get("max_samples", 30)),
        )
    elif name == "bagprobe_plot":
        out_path = plot_bag_summary(str(args["bag"]), str(args["out"]))
        content: list[dict[str, Any]] = [{"type": "text", "text": json.dumps({"out_path": out_path}, indent=2)}]
        if bool(args.get("return_image", False)):
            data = base64.b64encode(Path(out_path).read_bytes()).decode("ascii")
            content.append({"type": "image", "data": data, "mimeType": "image/png"})
        return {"content": content, "isError": False}
    elif name == "nav2probe_audit":
        res = audit_nav2_params(
            str(args["params"]), min_doorway_m=float(args.get("doorway", 0.0))
        ).to_dict()
    elif name == "nav2probe_run":
        res = run_live_goal_probe(
            float(args["x"]),
            float(args["y"]),
            yaw_deg=float(args.get("yaw", 0.0)),
            frame=str(args.get("frame", "map")),
            timeout=float(args.get("timeout", 25.0)),
            launcher=launcher,
        )
    else:
        return {"content": [{"type": "text", "text": f"Unknown tool: {name}"}], "isError": True}

    return {"content": [{"type": "text", "text": json.dumps(res, indent=2)}], "isError": False}


def handle_request(msg: dict[str, Any]) -> dict[str, Any] | None:
    method = msg.get("method")
    req_id = msg.get("id")
    params = msg.get("params") or {}

    if method == "notifications/initialized":
        return None
    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}
    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "rosdoctor-mcp", "version": __version__},
            },
        }
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}
    if method == "tools/call":
        try:
            result = dispatch_tool(str(params.get("name", "")), params.get("arguments") or {})
        except Exception as exc:  # noqa: BLE001
            result = {"content": [{"type": "text", "text": str(exc)}], "isError": True}
        return {"jsonrpc": "2.0", "id": req_id, "result": result}

    if req_id is None:
        return None
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="rosdoctor-mcp", description="Stdio MCP server for rosdoctor")
    ap.add_argument("--version", action="version", version=f"rosdoctor-mcp {__version__}")
    ap.parse_args(argv)

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            sys.stdout.write(
                json.dumps({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}}) + "\n"
            )
            sys.stdout.flush()
            continue
        resp = handle_request(msg)
        if resp is not None:
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
