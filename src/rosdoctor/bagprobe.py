"""bagprobe: AI-friendly rosbag2 (.mcap / .db3) post-mortem anomaly detector, slicer, and plotter."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from rosbags.highlevel import AnyReader

from rosdoctor import __version__
from rosdoctor.common import Issue


@dataclass
class TopicStats:
    topic: str
    msgtype: str
    count: int
    hz: float
    max_gap_s: float


@dataclass
class BagReport:
    bag_path: str
    duration_s: float
    total_messages: int
    topics: list[TopicStats] = field(default_factory=list)
    issues: list[Issue] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "bag_path": self.bag_path,
            "duration_s": round(self.duration_s, 3),
            "total_messages": self.total_messages,
            "topics": [
                {
                    "topic": t.topic,
                    "msgtype": t.msgtype,
                    "count": t.count,
                    "hz": round(t.hz, 2),
                    "max_gap_s": round(t.max_gap_s, 3),
                }
                for t in self.topics
            ],
            "issue_count": len(self.issues),
            "issues": [i.to_dict() for i in self.issues],
        }


def _quat_to_roll_pitch_deg(x: float, y: float, z: float, w: float) -> tuple[float, float]:
    sinr = 2.0 * (w * x + y * z)
    cosr = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr, cosr)
    sinp = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
    pitch = math.asin(sinp)
    return abs(math.degrees(roll)), abs(math.degrees(pitch))


def _msg_to_compact_dict(msg: Any, msgtype: str) -> dict[str, Any]:
    if "Twist" in msgtype and hasattr(msg, "linear"):
        tw = msg.twist if hasattr(msg, "twist") else msg
        return {
            "vx": round(float(tw.linear.x), 4),
            "vy": round(float(tw.linear.y), 4),
            "wz": round(float(tw.angular.z), 4),
        }
    if "Odometry" in msgtype and hasattr(msg, "pose"):
        p = msg.pose.pose.position
        tw = msg.twist.twist
        return {
            "x": round(float(p.x), 4),
            "y": round(float(p.y), 4),
            "z": round(float(p.z), 4),
            "vx": round(float(tw.linear.x), 4),
            "wz": round(float(tw.angular.z), 4),
        }
    if "Imu" in msgtype and hasattr(msg, "orientation"):
        q = msg.orientation
        r, p = _quat_to_roll_pitch_deg(float(q.x), float(q.y), float(q.z), float(q.w))
        return {"roll_deg": round(r, 2), "pitch_deg": round(p, 2)}
    return {"summary": str(msg)[:160]}


def inspect_bag(
    bag_path: str | Path,
    *,
    detect_anomalies: bool = True,
    max_tilt_deg: float = 55.0,
    stall_window_s: float = 2.0,
) -> BagReport:
    """Inspect a rosbag2 directory or .mcap file and optionally detect anomalies."""
    path = Path(bag_path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"bagprobe: bag path not found: {path}")

    timestamps_by_topic: dict[str, list[float]] = defaultdict(list)
    types_by_topic: dict[str, str] = {}
    issues: list[Issue] = []

    cmd_vel_series: list[tuple[float, float]] = []
    odom_series: list[tuple[float, float, float, float]] = []  # t, x, y, speed
    tilt_flagged = False
    diag_flagged: set[str] = set()

    with AnyReader([path]) as reader:
        start_ns = reader.start_time or 0
        end_ns = reader.end_time or start_ns
        duration_s = max(0.0, (end_ns - start_ns) / 1e9)
        total = 0

        for conn in reader.connections:
            types_by_topic[conn.topic] = conn.msgtype

        for conn, ts_ns, raw in reader.messages():
            total += 1
            t = (ts_ns - start_ns) / 1e9
            tlist = timestamps_by_topic[conn.topic]
            if detect_anomalies and tlist and t < tlist[-1] - 1e-4:
                issues.append(
                    Issue(
                        "error",
                        "TIMESTAMP_JUMP",
                        f"Topic '{conn.topic}' jumped backward at t={t:.2f}s (prev={tlist[-1]:.2f}s)",
                    )
                )
            tlist.append(t)

            if not detect_anomalies:
                continue

            mt = conn.msgtype
            if mt.endswith(("/Twist", "/TwistStamped", "/Odometry", "/Imu", "/DiagnosticArray")):
                try:
                    msg = reader.deserialize(raw, mt)
                except Exception:  # noqa: BLE001, S112
                    continue

                if mt.endswith("/Twist") and hasattr(msg, "linear"):
                    spd = math.hypot(float(msg.linear.x), float(msg.linear.y))
                    cmd_vel_series.append((t, spd))
                elif mt.endswith("/TwistStamped") and hasattr(msg, "twist"):
                    spd = math.hypot(float(msg.twist.linear.x), float(msg.twist.linear.y))
                    cmd_vel_series.append((t, spd))
                elif mt.endswith("/Odometry") and hasattr(msg, "pose"):
                    p = msg.pose.pose.position
                    tw = msg.twist.twist
                    spd = math.hypot(float(tw.linear.x), float(tw.linear.y))
                    odom_series.append((t, float(p.x), float(p.y), spd))
                elif mt.endswith("/Imu") and hasattr(msg, "orientation") and not tilt_flagged:
                    q = msg.orientation
                    r_deg, p_deg = _quat_to_roll_pitch_deg(float(q.x), float(q.y), float(q.z), float(q.w))
                    if r_deg > max_tilt_deg or p_deg > max_tilt_deg:
                        tilt_flagged = True
                        issues.append(
                            Issue(
                                "error",
                                "EXCESSIVE_TILT",
                                f"IMU tilt exceeded {max_tilt_deg:.0f} deg on '{conn.topic}' at t={t:.2f}s "
                                f"(roll={r_deg:.1f}, pitch={p_deg:.1f})",
                            )
                        )
                elif mt.endswith("/DiagnosticArray") and hasattr(msg, "status"):
                    for st in msg.status:
                        lvl = int.from_bytes(st.level, "little") if isinstance(st.level, (bytes, bytearray)) else int(st.level)
                        if lvl >= 2 and st.name not in diag_flagged:
                            diag_flagged.add(st.name)
                            issues.append(
                                Issue(
                                    "error",
                                    "DIAGNOSTIC_ERROR",
                                    f"Diagnostic error from '{st.name}' at t={t:.2f}s: {st.message}",
                                )
                            )

    topic_stats: list[TopicStats] = []
    for topic, tlist in sorted(timestamps_by_topic.items()):
        cnt = len(tlist)
        hz = cnt / duration_s if duration_s > 0 else 0.0
        gaps = [tlist[i] - tlist[i - 1] for i in range(1, cnt)] if cnt > 1 else [0.0]
        max_gap = max(gaps) if gaps else 0.0
        topic_stats.append(
            TopicStats(
                topic=topic,
                msgtype=types_by_topic.get(topic, "unknown"),
                count=cnt,
                hz=hz,
                max_gap_s=max_gap,
            )
        )
        if detect_anomalies and len(gaps) >= 5:
            med = float(np.median(gaps))
            if med > 0 and max_gap > max(1.0, 5.0 * med):
                issues.append(
                    Issue(
                        "warn",
                        "TOPIC_DROPOUT",
                        f"Topic '{topic}' had a {max_gap:.2f}s gap (median period {med:.3f}s)",
                    )
                )

    # Check cmd_vel vs odom stall
    if detect_anomalies and cmd_vel_series and odom_series:
        odom_t = np.array([o[0] for o in odom_series])
        odom_v = np.array([o[3] for o in odom_series])
        stall_start: float | None = None
        for ct, cv in cmd_vel_series:
            if cv < 0.15:
                stall_start = None
                continue
            idx = int(np.argmin(np.abs(odom_t - ct)))
            if abs(odom_t[idx] - ct) <= 0.5 and odom_v[idx] < 0.02:
                if stall_start is None:
                    stall_start = ct
                elif ct - stall_start >= stall_window_s:
                    issues.append(
                        Issue(
                            "error",
                            "CMD_VEL_STALL",
                            f"Robot commanded >0.15 m/s but odom speed <0.02 m/s from t={stall_start:.1f}s to t={ct:.1f}s",
                            hint="Check wheel slip, obstacle clipping, costmap block, or ros2_control effort limits.",
                        )
                    )
                    break
            else:
                stall_start = None

    return BagReport(
        bag_path=str(path),
        duration_s=duration_s,
        total_messages=total,
        topics=topic_stats,
        issues=issues,
    )


def slice_bag_topic(
    bag_path: str | Path,
    topic: str,
    *,
    start_s: float = 0.0,
    end_s: float | None = None,
    max_samples: int = 30,
) -> list[dict[str, Any]]:
    """Return compact JSON-serializable samples for a topic within [start_s, end_s]."""
    path = Path(bag_path).resolve()
    samples: list[dict[str, Any]] = []
    with AnyReader([path]) as reader:
        start_ns = reader.start_time or 0
        conns = [c for c in reader.connections if c.topic == topic]
        for conn, ts_ns, raw in reader.messages(connections=conns):
            t = (ts_ns - start_ns) / 1e9
            if t < start_s:
                continue
            if end_s is not None and t > end_s:
                break
            msg = reader.deserialize(raw, conn.msgtype)
            row = {"t": round(t, 3)}
            row.update(_msg_to_compact_dict(msg, conn.msgtype))
            samples.append(row)
            if len(samples) >= max_samples:
                break
    return samples


def plot_bag_summary(bag_path: str | Path, out_path: str | Path) -> str:
    """Render a clean 2-panel diagnostic PNG (cmd_vel vs odom speed + XY path or topic activity)."""
    path = Path(bag_path).resolve()
    cmd_t, cmd_v = [], []
    odom_t, odom_x, odom_y, odom_v = [], [], [], []
    topic_counts: dict[str, int] = defaultdict(int)

    with AnyReader([path]) as reader:
        start_ns = reader.start_time or 0
        for conn, ts_ns, raw in reader.messages():
            t = (ts_ns - start_ns) / 1e9
            topic_counts[conn.topic] += 1
            mt = conn.msgtype
            if mt.endswith(("/Twist", "/TwistStamped")):
                msg = reader.deserialize(raw, mt)
                tw = msg.twist if hasattr(msg, "twist") else msg
                cmd_t.append(t)
                cmd_v.append(math.hypot(float(tw.linear.x), float(tw.linear.y)))
            elif mt.endswith("/Odometry"):
                msg = reader.deserialize(raw, mt)
                p = msg.pose.pose.position
                tw = msg.twist.twist
                odom_t.append(t)
                odom_x.append(float(p.x))
                odom_y.append(float(p.y))
                odom_v.append(math.hypot(float(tw.linear.x), float(tw.linear.y)))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), dpi=130)
    ax0, ax1 = axes

    if cmd_t or odom_t:
        if cmd_t:
            ax0.plot(cmd_t, cmd_v, label="cmd_vel (m/s)", linewidth=1.8, color="#2563eb")
        if odom_t:
            ax0.plot(odom_t, odom_v, label="odom speed (m/s)", linewidth=1.8, color="#dc2626")
        ax0.set_title("Commanded vs Actual Speed")
        ax0.set_xlabel("Time (s)")
        ax0.set_ylabel("Speed (m/s)")
        ax0.grid(True, alpha=0.3)
        ax0.legend()
    else:
        ax0.text(0.5, 0.5, "No Twist/Odometry topics", ha="center", va="center")
        ax0.set_title("Speed Profile")

    if odom_x:
        ax1.plot(odom_x, odom_y, linewidth=1.8, color="#0f766e", label="odom path")
        ax1.scatter([odom_x[0]], [odom_y[0]], color="#16a34a", s=50, label="start", zorder=5)
        ax1.scatter([odom_x[-1]], [odom_y[-1]], color="#dc2626", s=50, label="end", zorder=5)
        ax1.set_aspect("equal", adjustable="datalim")
        ax1.set_title("XY Trajectory")
        ax1.set_xlabel("X (m)")
        ax1.set_ylabel("Y (m)")
        ax1.grid(True, alpha=0.3)
        ax1.legend()
    else:
        names = list(topic_counts.keys())[:8]
        vals = [topic_counts[n] for n in names]
        ax1.barh(names, vals, color="#334155")
        ax1.set_title("Message Counts by Topic")
        ax1.set_xlabel("Messages")

    fig.tight_layout()
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest)
    plt.close(fig)
    return str(dest)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="bagprobe",
        description="AI-friendly rosbag2 (.mcap / .db3) anomaly detector, slicer, and plotter.",
    )
    ap.add_argument("--version", action="version", version=f"bagprobe {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("info", help="Summarize bag duration, topics, rates, and max gaps")
    p.add_argument("bag", help="Path to rosbag2 directory or .mcap file")
    p.add_argument("--json", action="store_true", dest="as_json")

    p = sub.add_parser("anomalies", help="Detect dropouts, timestamp jumps, cmd_vel stalls, tilt, and diag errors")
    p.add_argument("bag", help="Path to rosbag2 directory or .mcap file")
    p.add_argument("--max-tilt", type=float, default=55.0)
    p.add_argument("--stall-sec", type=float, default=2.0)
    p.add_argument("--json", action="store_true", dest="as_json")

    p = sub.add_parser("slice", help="Extract compact JSON samples from a topic time window")
    p.add_argument("bag", help="Path to rosbag2 directory or .mcap file")
    p.add_argument("--topic", required=True)
    p.add_argument("--start", type=float, default=0.0)
    p.add_argument("--end", type=float, default=None)
    p.add_argument("--max", type=int, default=30, dest="max_samples")

    p = sub.add_parser("plot", help="Render a 2-panel diagnostic PNG (speed + trajectory)")
    p.add_argument("bag", help="Path to rosbag2 directory or .mcap file")
    p.add_argument("--out", required=True, help="Output PNG path")

    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.cmd == "info":
            rep = inspect_bag(args.bag, detect_anomalies=False)
            if args.as_json:
                print(json.dumps(rep.to_dict(), indent=2))
            else:
                print(f"=== bagprobe info: {rep.bag_path} ({rep.duration_s:.2f}s, {rep.total_messages} msgs) ===")
                for t in rep.topics:
                    print(f"  {t.topic:28s} {t.msgtype:34s} n={t.count:5d} hz={t.hz:6.1f} max_gap={t.max_gap_s:.2f}s")
            return 0

        if args.cmd == "anomalies":
            rep = inspect_bag(
                args.bag,
                detect_anomalies=True,
                max_tilt_deg=args.max_tilt,
                stall_window_s=args.stall_sec,
            )
            if args.as_json:
                print(json.dumps(rep.to_dict(), indent=2))
            else:
                print(f"=== bagprobe anomalies: {rep.bag_path} | issues={len(rep.issues)} ===")
                for iss in rep.issues:
                    print(f"  [{iss.severity.upper()}:{iss.kind}] {iss.message}")
                    if iss.hint:
                        print(f"    -> {iss.hint}")
            return 1 if any(i.severity == "error" for i in rep.issues) else 0

        if args.cmd == "slice":
            rows = slice_bag_topic(
                args.bag,
                args.topic,
                start_s=args.start,
                end_s=args.end,
                max_samples=args.max_samples,
            )
            print(json.dumps(rows, indent=2))
            return 0

        if args.cmd == "plot":
            out = plot_bag_summary(args.bag, args.out)
            print(out)
            return 0
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
