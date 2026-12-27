# rosdoctor

AI-agent diagnostic suite for the ROS 2 ecosystem: live graph/QoS/TF/lifecycle auditing (`rosdoctor`), rosbag2 `.mcap`/`.db3` post-mortem analysis and plotting (`bagprobe`), URDF/Xacro + `ros2_control` linting (`urdfcheck`), Nav2 YAML/goal probing (`nav2probe`), and a stdio MCP server (`rosdoctor-mcp`).

Part of the robotics agent toolset alongside [gzcam](https://github.com/devanshgupta5007-code/gzcam) (Gazebo Sim) and [rvizcam](https://github.com/devanshgupta5007-code/rvizcam) (RViz2).

## Tools Included

### 1. `rosdoctor` — Live ROS 2 Graph, QoS, `use_sim_time`, Lifecycle & TF Auditor
- Catches silent **QoS reliability** (`BEST_EFFORT` pub vs `RELIABLE` sub) and **QoS durability** (`VOLATILE` pub vs `TRANSIENT_LOCAL` sub) mismatches.
- Flags **mixed `use_sim_time`** across active nodes and **inactive lifecycle nodes**.
- Samples `/tf` and `/tf_static` to catch **disconnected TF trees**, **multiple parents**, **cycles**, and **identity-rotated `*_optical_frame`** bugs.

### 2. `bagprobe` — AI-Friendly `rosbag2` (`.mcap` / `.db3`) Post-Mortem Debugger
- Pure-Python bag reader (no ROS 2 install required on the host).
- `info`: duration, message counts, per-topic Hz, and max gaps.
- `anomalies`: detects topic dropouts, backward timestamp jumps, `cmd_vel` vs `odom` stalls, excessive IMU tilt, and `/diagnostics` errors.
- `slice`: extracts compact JSON samples for any time window.
- `plot`: renders a clean 2-panel diagnostic PNG (commanded vs actual speed + XY trajectory).

### 3. `urdfcheck` — Physics, Drift & `ros2_control` Consistency Linter
- Validates mass > 0, positive-definite inertia tensors (Sylvester's criterion + triangle inequality), missing mesh URIs, visual-vs-collision origin drift (> 5 cm), and joint limits.
- Cross-checks `controllers.yaml` (`left_wheel_names`, `right_wheel_names`, `wheel_radius`, `wheel_separation`) against actual URDF joints and cylinder geometry.

### 4. `nav2probe` — Static Nav2 YAML Auditor & Live Goal Failure Explainer
- `audit`: flags mixed `use_sim_time`, conflicting `robot_base_frame`, `inflation_radius <= robot_radius`, and doorway clearance conflicts.
- `run`: sends a live `NavigateToPose` test goal and returns a structured JSON outcome, recovery count, and failure diagnosis.

### 5. `rosdoctor-mcp` & Agent Skill
- Zero-extra-dependency stdio MCP server exposing all diagnostic tools for Claude Code, Codex, and Antigravity.
- Drop-in skill at [`skill/SKILL.md`](skill/SKILL.md).

## Installation

```bash
uv tool install git+https://github.com/devanshgupta5007-code/rosdoctor
# Or editable local development:
uv tool install --editable .
```

## Quick Start

```bash
# Static checks (no ROS 2 needed)
urdfcheck examples/clean_bot.urdf --controllers examples/controllers.yaml
nav2probe audit examples/nav2_params.yaml --doorway 0.85

# Live ROS 2 graph & TF audit (works with --launcher or ROSDOCTOR_LAUNCHER)
rosdoctor all --json
rosdoctor all --launcher "distrobox enter ros2-humble --"

# Post-mortem rosbag2 analysis
bagprobe info my_run/
bagprobe anomalies my_run/ --json
bagprobe slice my_run/ --topic /odom --start 5 --end 10
bagprobe plot my_run/ --out diag.png

# Live Nav2 goal probe
nav2probe run 3.0 -1.5 --yaw 90 --timeout 30
```

## License

MIT — see [LICENSE](LICENSE).
