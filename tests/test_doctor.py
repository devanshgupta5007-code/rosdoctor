"""Unit tests for rosdoctor (QoS, use_sim_time, lifecycle, and TF tree analysis)."""

from __future__ import annotations

from rosdoctor.doctor import (
    TFEdge,
    analyze_tf_edges,
    check_sim_time_consistency,
    check_topic_qos,
    parse_tf_echo_edges,
    parse_topic_info_verbose,
)


def test_qos_mismatch_detection():
    verbose = """
Type: sensor_msgs/msg/LaserScan
Node name: lidar_node
Endpoint type: PUBLISHER
QoS profile:
  Reliability: BEST_EFFORT
  Durability: VOLATILE

Node name: rviz2
Endpoint type: SUBSCRIPTION
QoS profile:
  Reliability: RELIABLE
  Durability: TRANSIENT_LOCAL
"""
    eps = parse_topic_info_verbose(verbose)
    assert len(eps) == 2
    issues = check_topic_qos("/scan", eps)
    kinds = {i.kind for i in issues}
    assert "QOS_RELIABILITY_MISMATCH" in kinds
    assert "QOS_DURABILITY_MISMATCH" in kinds


def test_sim_time_consistency():
    assert check_sim_time_consistency({"/a": True, "/b": True}) == []
    issues = check_sim_time_consistency({"/a": True, "/b": False})
    assert len(issues) == 1
    assert issues[0].kind == "SIM_TIME_MISMATCH"


def test_tf_echo_parse_and_anomalies():
    sample = """
transforms:
- header:
    frame_id: map
  child_frame_id: odom
  transform:
    rotation:
      x: 0.0
      y: 0.0
      z: 0.0
      w: 1.0
- header:
    frame_id: camera_link
  child_frame_id: camera_optical_frame
  transform:
    rotation:
      x: 0.0
      y: 0.0
      z: 0.0
      w: 1.0
"""
    edges = parse_tf_echo_edges(sample)
    assert len(edges) == 2
    issues, _tree, roots = analyze_tf_edges(edges)
    kinds = {i.kind for i in issues}
    assert "TF_DISCONNECTED" in kinds
    assert "TF_OPTICAL_IDENTITY" in kinds
    assert roots == ["camera_link", "map"]

    # Multiple parents check
    dup_issues, _, _ = analyze_tf_edges(
        [TFEdge("odom", "base_link"), TFEdge("map", "base_link")]
    )
    assert any(i.kind == "TF_MULTIPLE_PARENTS" for i in dup_issues)


def test_topic_info_namespace_and_mermaid():
    verbose = """
Node name: lidar_node
Node namespace: /robot1
Endpoint type: PUBLISHER
Reliability: BEST_EFFORT
Durability: VOLATILE

Node name: rviz2
Node namespace: /
Endpoint type: SUBSCRIPTION
Reliability: RELIABLE
Durability: VOLATILE
"""
    eps = parse_topic_info_verbose(verbose)
    assert [e.node for e in eps] == ["/robot1/lidar_node", "rviz2"]

    from rosdoctor.doctor import tf_tree_to_mermaid

    mmd = tf_tree_to_mermaid({"map": ["odom"], "odom": ["base-link"]})
    assert "flowchart TD" in mmd
    assert 'map["map"] --> odom["odom"]' in mmd
    assert 'odom["odom"] --> base_link["base-link"]' in mmd


def test_tf_partial_rotation_non_unit_quat_and_cycle():
    partial = """
transforms:
- header:
    frame_id: camera_link
  child_frame_id: camera_optical_frame
---
transforms:
- header:
    frame_id: camera_link
  child_frame_id: bad_quat
  transform:
    rotation: {x: 0.0, y: 0.0, z: 0.0, w: 2.0}
---
transforms:
- header:
    frame_id: a
  child_frame_id: b
"""
    edges = parse_tf_echo_edges(partial)
    assert len(edges) == 3
    assert edges[0].has_rotation is False
    issues, _, _ = analyze_tf_edges(edges)
    kinds = {i.kind for i in issues}
    assert "TF_OPTICAL_IDENTITY" not in kinds
    assert "TF_NON_UNIT_QUAT" in kinds

    cyc_issues, _, _ = analyze_tf_edges([TFEdge("a", "b"), TFEdge("b", "a")])
    assert any(i.kind == "TF_CYCLE" for i in cyc_issues)

    # Truncated trailing YAML document falls back to regex without losing earlier docs
    trunc = """
transforms:
- header:
    frame_id: map
  child_frame_id: odom
  transform:
    rotation: {x: 0.0, y: 0.0, z: 0.0, w: 1.0}
---
transforms:
- header:
    frame_id: odom
  child_frame_id: base_link
  transform:
    rotation:
      x: 0.0
      y: 0.0
      z: [unclosed
"""
    tedges = parse_tf_echo_edges(trunc)
    assert [(e.parent, e.child) for e in tedges] == [("map", "odom"), ("odom", "base_link")]
    assert tedges[1].has_rotation is False


def test_live_graph_lifecycle_missing_clock_and_main_guards(monkeypatch, capsys):
    from rosdoctor import doctor

    def fake_ros2(_launcher, *args, timeout=8.0):
        if args == ("topic", "list"):
            return 0, "/scan\n", ""
        if args[:3] == ("topic", "info", "-v"):
            return 0, "", ""
        if args == ("node", "list"):
            return 0, "/sim_node\n", ""
        if args[:3] == ("param", "get", "/sim_node"):
            return 0, "Boolean value is: True\n", ""
        if args == ("lifecycle", "nodes"):
            return 0, "/nav\n", ""
        if args[:3] == ("lifecycle", "get", "/nav"):
            return 0, "inactive [2]\n", ""
        return 1, "", "unexpected"

    monkeypatch.setattr(doctor, "run_ros2", fake_ros2)
    rep = doctor.audit_live_graph()
    kinds = {i.kind for i in rep.issues}
    assert "MISSING_CLOCK" in kinds
    assert "LIFECYCLE_NOT_ACTIVE" in kinds

    # Unclosed launcher quote exits cleanly with 2
    assert doctor.main(["all", "--launcher", "'unclosed"]) == 2

    # all mode short-circuits audit_live_tf on ROS2_UNREACHABLE
    tf_called = False

    def fail_ros2(_launcher, *args, timeout=8.0):
        return 127, "", "ros2 not found"

    def spy_tf(_launcher=None):
        nonlocal tf_called
        tf_called = True
        return doctor.DoctorReport(mode="tf")

    monkeypatch.setattr(doctor, "run_ros2", fail_ros2)
    monkeypatch.setattr(doctor, "audit_live_tf", spy_tf)
    assert doctor.main(["all"]) == 1
    assert tf_called is False

    # --tf-mermaid prints Mermaid directly
    monkeypatch.setattr(
        doctor,
        "audit_live_tf",
        lambda _launcher=None: doctor.DoctorReport(
            mode="tf", tf_roots=["map"], tf_tree={"map": ["odom"]}
        ),
    )
    capsys.readouterr()
    assert doctor.main(["tf", "--tf-mermaid"]) == 0
    assert 'map["map"] --> odom["odom"]' in capsys.readouterr().out


def test_run_ros2_preserves_partial_stdout_on_timeout(monkeypatch):
    import subprocess

    from rosdoctor import common

    def fake_run(*_args, **_kwargs):
        raise subprocess.TimeoutExpired(cmd=["ros2"], timeout=1.5, output="partial yaml\n")

    monkeypatch.setattr(subprocess, "run", fake_run)
    rc, out, _err = common.run_ros2(None, "topic", "echo", "/tf", timeout=1.5)
    assert rc == 124
    assert out == "partial yaml\n"

