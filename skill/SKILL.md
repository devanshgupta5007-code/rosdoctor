---
name: rosdoctor
description: >
  Diagnose ROS 2 systems for AI coding agents: live graph QoS/use_sim_time/lifecycle/TF
  audits (`rosdoctor`), rosbag2 .mcap/.db3 post-mortem anomaly detection and plotting
  (`bagprobe`), URDF/Xacro + ros2_control linting (`urdfcheck`), and Nav2 YAML/goal
  probing (`nav2probe`).
license: MIT
---

# rosdoctor — ROS 2 Agent Diagnostic Suite

## Workflow

1. **Static checks before booting ROS 2**:
   ```bash
   urdfcheck robot.urdf.xacro --controllers controllers.yaml
   nav2probe audit nav2_params.yaml --doorway 0.85
   ```

2. **Live ROS 2 graph & TF check**:
   ```bash
   rosdoctor all --json
   # Inside Docker/Distrobox:
   rosdoctor all --launcher "distrobox enter ros2-humble --" --json
   ```

3. **Post-mortem rosbag2 debugging**:
   ```bash
   bagprobe anomalies run_01/ --json
   bagprobe slice run_01/ --topic /odom --start 10 --end 15
   bagprobe plot run_01/ --out run_01_diag.png
   ```

4. **Test Nav2 goal execution**:
   ```bash
   nav2probe run 3.5 -1.2 --yaw 90 --timeout 30
   ```
