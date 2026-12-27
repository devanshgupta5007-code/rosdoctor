"""End-to-end tests for bagprobe using a real synthetic rosbag2 created via rosbags."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from rosbags.rosbag2 import Writer
from rosbags.typesys import Stores, get_typestore

from rosdoctor.bagprobe import inspect_bag, plot_bag_summary, slice_bag_topic


def _make_synthetic_bag(bag_dir: Path) -> Path:
    typestore = get_typestore(Stores.ROS2_HUMBLE)
    Twist = typestore.types["geometry_msgs/msg/Twist"]
    Vector3 = typestore.types["geometry_msgs/msg/Vector3"]
    Odometry = typestore.types["nav_msgs/msg/Odometry"]
    Header = typestore.types["std_msgs/msg/Header"]
    Time = typestore.types["builtin_interfaces/msg/Time"]
    PoseWithCov = typestore.types["geometry_msgs/msg/PoseWithCovariance"]
    Pose = typestore.types["geometry_msgs/msg/Pose"]
    Point = typestore.types["geometry_msgs/msg/Point"]
    Quat = typestore.types["geometry_msgs/msg/Quaternion"]
    TwistWithCov = typestore.types["geometry_msgs/msg/TwistWithCovariance"]

    with Writer(bag_dir, version=9) as writer:
        c_cmd = writer.add_connection("/cmd_vel", "geometry_msgs/msg/Twist", typestore=typestore)
        c_odom = writer.add_connection("/odom", "nav_msgs/msg/Odometry", typestore=typestore)

        cov = np.zeros(36, dtype=np.float64)
        # 5 seconds at 10 Hz: commanded 0.5 m/s, but odom stays stuck at 0.0 m/s!
        for i in range(50):
            ts_ns = int((1000.0 + i * 0.1) * 1e9)
            tw = Twist(linear=Vector3(x=0.5, y=0.0, z=0.0), angular=Vector3(x=0.0, y=0.0, z=0.0))
            writer.write(c_cmd, ts_ns, typestore.serialize_cdr(tw, c_cmd.msgtype))

            od = Odometry(
                header=Header(stamp=Time(sec=1000 + i // 10, nanosec=(i % 10) * 100_000_000), frame_id="odom"),
                child_frame_id="base_link",
                pose=PoseWithCov(
                    pose=Pose(position=Point(x=0.0, y=0.0, z=0.0), orientation=Quat(x=0.0, y=0.0, z=0.0, w=1.0)),
                    covariance=cov,
                ),
                twist=TwistWithCov(
                    twist=Twist(linear=Vector3(x=0.0, y=0.0, z=0.0), angular=Vector3(x=0.0, y=0.0, z=0.0)),
                    covariance=cov,
                ),
            )
            writer.write(c_odom, ts_ns, typestore.serialize_cdr(od, c_odom.msgtype))
    return bag_dir


def test_bagprobe_info_anomalies_slice_and_plot(tmp_path: Path):
    bag_dir = _make_synthetic_bag(tmp_path / "stall_bag")

    rep = inspect_bag(bag_dir, detect_anomalies=True, stall_window_s=1.5)
    assert rep.total_messages == 100
    assert any(i.kind == "CMD_VEL_STALL" for i in rep.issues)

    rows = slice_bag_topic(bag_dir, "/cmd_vel", start_s=1.0, end_s=2.0, max_samples=5)
    assert len(rows) == 5
    assert rows[0]["vx"] == 0.5

    out_png = tmp_path / "diag.png"
    plot_bag_summary(bag_dir, out_png)
    assert out_png.is_file() and out_png.stat().st_size > 5000
