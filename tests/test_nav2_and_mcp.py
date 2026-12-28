"""Unit tests for nav2probe and rosdoctor-mcp."""

from __future__ import annotations

import json
from pathlib import Path

from rosdoctor.mcp_server import handle_request
from rosdoctor.nav2probe import audit_nav2_params

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_nav2probe_clean_and_buggy(tmp_path: Path):
    clean = audit_nav2_params(REPO_ROOT / "examples" / "nav2_params.yaml", min_doorway_m=0.85)
    assert clean.issue_count == 0

    bad = tmp_path / "bad_nav2.yaml"
    bad.write_text(
        """
amcl:
  ros__parameters:
    use_sim_time: true
    robot_base_frame: base_link
bt_navigator:
  ros__parameters:
    use_sim_time: false
    robot_base_frame: base_footprint
local_costmap:
  local_costmap:
    ros__parameters:
      robot_radius: 0.45
      inflation_layer:
        inflation_radius: 0.30
""",
        encoding="utf-8",
    )
    rep = audit_nav2_params(bad, min_doorway_m=0.80)
    kinds = {i.kind for i in rep.issues}
    assert "SIM_TIME_MISMATCH" in kinds
    assert "BASE_FRAME_MISMATCH" in kinds
    assert "INFLATION_TOO_SMALL" in kinds
    assert "FOOTPRINT_EXCEEDS_DOORWAY" in kinds


def test_rosdoctor_mcp_protocol():
    init = handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init is not None and init["result"]["serverInfo"]["name"] == "rosdoctor-mcp"

    listed = handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
    assert listed is not None
    names = {t["name"] for t in listed["result"]["tools"]}
    assert {
        "rosdoctor_graph",
        "rosdoctor_tf",
        "urdfcheck_audit",
        "bagprobe_anomalies",
        "bagprobe_plot",
        "nav2probe_audit",
        "nav2probe_run",
    } <= names

    called = handle_request(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "nav2probe_audit",
                "arguments": {"params": str(REPO_ROOT / "examples" / "nav2_params.yaml")},
            },
        }
    )
    assert called is not None and called["result"]["isError"] is False
    data = json.loads(called["result"]["content"][0]["text"])
    assert data["issue_count"] == 0


def test_nav2probe_footprint_namespaces_plugins_and_goal_probe(tmp_path: Path, monkeypatch, capsys):
    from rosdoctor import nav2probe

    yaml_path = tmp_path / "ns_nav2.yaml"
    yaml_path.write_text(
        """
robot1:
  local_costmap:
    local_costmap:
      ros__parameters:
        footprint: [[-0.3, -0.4], [0.3, -0.4], [0.3, 0.4], [-0.3, 0.4]]
        footprint_padding: 0.05
        plugins: ["static_layer", "missing_layer"]
        static_layer:
          plugin: "nav2_costmap_2d::StaticLayer"
        inflation_layer:
          inflation_radius: 0.1
  global_costmap:
    ros__parameters:
      robot_radius: true
""",
        encoding="utf-8",
    )
    rep = audit_nav2_params(yaml_path, min_doorway_m=0.65)
    kinds = {i.kind for i in rep.issues}
    # min_width = 0.6 + 2*0.05 = 0.70 >= 0.65 even with no active inflation_layer
    assert "FOOTPRINT_EXCEEDS_DOORWAY" in kinds
    assert "MISSING_PLUGIN_CONFIG" in kinds
    assert "INFLATION_TOO_SMALL" not in kinds
    assert "MISSING_FOOTPRINT" in kinds

    bad_yaml = tmp_path / "broken.yaml"
    bad_yaml.write_text(": [unclosed", encoding="utf-8")
    assert nav2probe.main(["audit", str(bad_yaml)]) == 2

    calls: list[tuple[str, ...]] = []

    def fake_ros2(_launcher, *args, timeout=8.0):
        calls.append(args)
        if args[:3] == ("action", "send_goal", "/navigate_to_pose"):
            return 124, "", "timeout"
        return 0, "", ""

    monkeypatch.setattr(nav2probe, "run_ros2", fake_ros2)
    res = nav2probe.run_live_goal_probe(1.0, 2.0, frame="map'bad", timeout=5.0)
    assert res["status"] == "TIMEOUT"
    assert any("cancel_goal" in " ".join(c) for c in calls)
    import yaml

    assert yaml.safe_load(calls[0][4])["pose"]["header"]["frame_id"] == "map'bad"

    monkeypatch.setattr(
        nav2probe, "run_ros2", lambda *_a, **_k: (0, "Goal finished with status: CANCELED", "")
    )
    assert nav2probe.run_live_goal_probe(0.0, 0.0)["status"] == "CANCELED"

    # CLI run without --json prints human-readable summary; with --json prints JSON
    capsys.readouterr()
    assert nav2probe.main(["run", "1.0", "2.0"]) == 1
    assert "=== nav2probe run:" in capsys.readouterr().out
    assert nav2probe.main(["run", "1.0", "2.0", "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["status"] == "CANCELED"


def test_mcp_ping_parse_error_new_tools_and_plot_image(tmp_path: Path, monkeypatch, capsys):
    import io

    from rosbags.rosbag2 import Writer
    from rosbags.typesys import Stores, get_typestore

    from rosdoctor import mcp_server

    assert handle_request({"jsonrpc": "2.0", "id": 9, "method": "ping"}) == {
        "jsonrpc": "2.0",
        "id": 9,
        "result": {},
    }

    monkeypatch.setattr("sys.stdin", io.StringIO("{not json\n"))
    capsys.readouterr()
    assert mcp_server.main([]) == 0
    err_resp = json.loads(capsys.readouterr().out.strip())
    assert err_resp["error"]["code"] == -32700

    # rosdoctor_all and rosdoctor_graph new flags
    listed = handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
    assert listed is not None
    tools = {t["name"]: t for t in listed["result"]["tools"]}
    assert {"rosdoctor_all", "bagprobe_info"} <= set(tools)
    assert "no_sim_time" in tools["rosdoctor_graph"]["inputSchema"]["properties"]
    assert "no_lifecycle" in tools["rosdoctor_graph"]["inputSchema"]["properties"]

    seen_flags: dict[str, bool] = {}

    def fake_graph(_launcher, *, include_dangling=False, check_sim_time=True, check_lifecycle=True):
        seen_flags["sim"] = check_sim_time
        seen_flags["lc"] = check_lifecycle
        return mcp_server.DoctorReport(mode="graph")

    monkeypatch.setattr(mcp_server, "audit_live_graph", fake_graph)
    monkeypatch.setattr(mcp_server, "audit_live_tf", lambda _l: mcp_server.DoctorReport(mode="tf"))
    all_res = handle_request(
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {"name": "rosdoctor_all", "arguments": {"no_sim_time": True, "no_lifecycle": True}},
        }
    )
    assert all_res is not None and all_res["result"]["isError"] is False
    assert seen_flags == {"sim": False, "lc": False}

    # Minimal bag for bagprobe_info and bagprobe_plot(return_image=True)
    bag_dir = tmp_path / "mini_bag"
    ts = get_typestore(Stores.ROS2_HUMBLE)
    Twist = ts.types["geometry_msgs/msg/Twist"]
    Vec3 = ts.types["geometry_msgs/msg/Vector3"]
    with Writer(bag_dir, version=9) as w:
        c = w.add_connection("/cmd_vel", "geometry_msgs/msg/Twist", typestore=ts)
        w.write(c, 1_000_000_000, ts.serialize_cdr(Twist(linear=Vec3(x=0.2, y=0.0, z=0.0), angular=Vec3(x=0.0, y=0.0, z=0.0)), c.msgtype))

    info_res = handle_request(
        {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "bagprobe_info", "arguments": {"bag": str(bag_dir)}}}
    )
    assert info_res is not None and info_res["result"]["isError"] is False
    assert json.loads(info_res["result"]["content"][0]["text"])["total_messages"] == 1

    out_png = tmp_path / "mcp.png"
    plot_res = handle_request(
        {
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {"name": "bagprobe_plot", "arguments": {"bag": str(bag_dir), "out": str(out_png), "return_image": True}},
        }
    )
    assert plot_res is not None and plot_res["result"]["isError"] is False
    blocks = plot_res["result"]["content"]
    assert len(blocks) == 2 and blocks[1]["type"] == "image" and blocks[1]["mimeType"] == "image/png"
    assert len(blocks[1]["data"]) > 100

