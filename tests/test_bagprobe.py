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


def test_bagprobe_compact_formatters_and_lazy_matplotlib():
    import subprocess
    import sys
    from types import SimpleNamespace

    from rosdoctor.bagprobe import _msg_to_compact_dict

    tws = SimpleNamespace(twist=SimpleNamespace(linear=SimpleNamespace(x=0.4, y=0.0), angular=SimpleNamespace(z=-0.2)))
    assert _msg_to_compact_dict(tws, "geometry_msgs/msg/TwistStamped") == {"vx": 0.4, "vy": 0.0, "wz": -0.2}

    scan = SimpleNamespace(ranges=[0.0, float("inf"), 1.2, 3.5, 20.0], range_min=0.1, range_max=10.0)
    assert _msg_to_compact_dict(scan, "sensor_msgs/msg/LaserScan") == {
        "n": 5,
        "valid": 2,
        "min_range": 1.2,
        "max_range": 3.5,
    }

    js = SimpleNamespace(name=["j1"], position=[0.5], velocity=[1.0])
    assert _msg_to_compact_dict(js, "sensor_msgs/msg/JointState") == {
        "names": ["j1"],
        "position": [0.5],
        "velocity": [1.0],
    }

    bat = SimpleNamespace(voltage=24.5, percentage=0.8, current=float("nan"))
    assert _msg_to_compact_dict(bat, "sensor_msgs/msg/BatteryState") == {
        "voltage": 24.5,
        "percentage": 0.8,
        "current": None,
    }

    ps = SimpleNamespace(
        pose=SimpleNamespace(
            position=SimpleNamespace(x=1.0, y=2.0, z=0.0),
            orientation=SimpleNamespace(x=0.0, y=0.0, z=0.0, w=2.0),
        )
    )
    assert _msg_to_compact_dict(ps, "geometry_msgs/msg/PoseStamped") == {
        "x": 1.0,
        "y": 2.0,
        "z": 0.0,
        "roll_deg": 0.0,
        "pitch_deg": 0.0,
        "yaw_deg": 0.0,
    }

    proc = subprocess.run(
        [sys.executable, "-c", "import sys, rosdoctor.bagprobe; print('matplotlib' in sys.modules)"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout.strip() == "False"


def test_bagprobe_angular_stall_imu_cov_ts_jump_and_uniform_slice(tmp_path: Path):
    import pytest

    bag_dir = tmp_path / "extra_bag"
    typestore = get_typestore(Stores.ROS2_HUMBLE)
    Twist = typestore.types["geometry_msgs/msg/Twist"]
    Vector3 = typestore.types["geometry_msgs/msg/Vector3"]
    Odometry = typestore.types["nav_msgs/msg/Odometry"]
    Imu = typestore.types["sensor_msgs/msg/Imu"]
    Header = typestore.types["std_msgs/msg/Header"]
    Time = typestore.types["builtin_interfaces/msg/Time"]
    PoseWithCov = typestore.types["geometry_msgs/msg/PoseWithCovariance"]
    Pose = typestore.types["geometry_msgs/msg/Pose"]
    Point = typestore.types["geometry_msgs/msg/Point"]
    Quat = typestore.types["geometry_msgs/msg/Quaternion"]
    TwistWithCov = typestore.types["geometry_msgs/msg/TwistWithCovariance"]

    with Writer(bag_dir, version=9) as writer:
        c_cmd = writer.add_connection("/alt/cmd_vel", "geometry_msgs/msg/Twist", typestore=typestore)
        c_odom = writer.add_connection("/alt/odom", "nav_msgs/msg/Odometry", typestore=typestore)
        c_imu = writer.add_connection("/imu", "sensor_msgs/msg/Imu", typestore=typestore)
        cov36 = np.zeros(36, dtype=np.float64)
        bad_cov9 = np.zeros(9, dtype=np.float64)
        bad_cov9[0] = -1.0

        for i in range(30):
            ts_ns = int((1000.0 + i * 0.1) * 1e9)
            tw = Twist(linear=Vector3(x=0.0, y=0.0, z=0.0), angular=Vector3(x=0.0, y=0.0, z=0.6))
            writer.write(c_cmd, ts_ns, typestore.serialize_cdr(tw, c_cmd.msgtype))
            od = Odometry(
                header=Header(stamp=Time(sec=1000 + i // 10, nanosec=(i % 10) * 100_000_000), frame_id="odom"),
                child_frame_id="base_link",
                pose=PoseWithCov(
                    pose=Pose(position=Point(x=0.0, y=0.0, z=0.0), orientation=Quat(x=0.0, y=0.0, z=0.0, w=1.0)),
                    covariance=cov36,
                ),
                twist=TwistWithCov(
                    twist=Twist(linear=Vector3(x=0.0, y=0.0, z=0.0), angular=Vector3(x=0.0, y=0.0, z=0.0)),
                    covariance=cov36,
                ),
            )
            writer.write(c_odom, ts_ns, typestore.serialize_cdr(od, c_odom.msgtype))
            # Flipped orientation must be ignored when orientation_covariance[0] < 0
            imu = Imu(
                header=Header(stamp=Time(sec=1000 + i // 10, nanosec=(i % 10) * 100_000_000), frame_id="imu"),
                orientation=Quat(x=1.0, y=0.0, z=0.0, w=0.0),
                orientation_covariance=bad_cov9,
                angular_velocity=Vector3(x=0.0, y=0.0, z=0.0),
                angular_velocity_covariance=np.zeros(9, dtype=np.float64),
                linear_acceleration=Vector3(x=0.0, y=0.0, z=9.8),
                linear_acceleration_covariance=np.zeros(9, dtype=np.float64),
            )
            # Trigger 2 backward timestamp jumps on /imu
            imu_ts = ts_ns - (200_000_000 if i in (10, 20) else 0)
            writer.write(c_imu, imu_ts, typestore.serialize_cdr(imu, c_imu.msgtype))

    rep = inspect_bag(bag_dir, stall_window_s=1.0, cmd_topic="/alt/cmd_vel", odom_topic="/alt/odom")
    assert any(i.kind == "CMD_VEL_STALL" and "rad/s" in i.message for i in rep.issues)
    assert not any(i.kind == "EXCESSIVE_TILT" for i in rep.issues)

    # Real rosbag2 readers sort by timestamp, so simulate backward jumps directly
    from types import SimpleNamespace

    from rosdoctor import bagprobe

    class _FakeReader:
        def __init__(self, _paths):
            self.start_time = 0
            self.end_time = 5_000_000_000
            self.connections = [SimpleNamespace(topic="/imu", msgtype="sensor_msgs/msg/Imu")]

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

        def messages(self):
            c = self.connections[0]
            for ns in (1_000_000_000, 2_000_000_000, 1_500_000_000, 2_500_000_000, 1_000_000_000):
                yield c, ns, b""

        def deserialize(self, _raw, _mt):
            raise RuntimeError("unused")

    orig_reader = bagprobe.AnyReader
    bagprobe.AnyReader = _FakeReader
    try:
        jrep = inspect_bag(bag_dir, detect_anomalies=True)
    finally:
        bagprobe.AnyReader = orig_reader
    jumps = [i for i in jrep.issues if i.kind == "TIMESTAMP_JUMP"]
    assert len(jumps) == 1 and "2 time(s)" in jumps[0].message

    assert slice_bag_topic(bag_dir, "/missing") == []
    uni = slice_bag_topic(bag_dir, "/alt/cmd_vel", start_s=0.0, end_s=2.9, max_samples=4, uniform=True)
    assert len(uni) == 4
    assert uni[0]["t"] == 0.0 and uni[-1]["t"] == 2.9

    with pytest.raises(FileNotFoundError):
        slice_bag_topic(tmp_path / "nope", "/cmd_vel")

