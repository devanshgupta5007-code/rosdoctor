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
