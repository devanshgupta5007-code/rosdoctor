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
