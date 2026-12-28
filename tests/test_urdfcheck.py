"""Unit tests for urdfcheck (inertia, drift, meshes, limits, ros2_control)."""

from __future__ import annotations

from pathlib import Path

from rosdoctor.urdfcheck import audit_urdf
from rosdoctor.urdfcheck import main as urdf_main

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_clean_example_urdf_with_controllers():
    rep = audit_urdf(
        REPO_ROOT / "examples" / "clean_bot.urdf",
        controllers_path=REPO_ROOT / "examples" / "controllers.yaml",
    )
    assert rep.issue_count == 0
    assert (
        urdf_main(
            [
                str(REPO_ROOT / "examples" / "clean_bot.urdf"),
                "--controllers",
                str(REPO_ROOT / "examples" / "controllers.yaml"),
            ]
        )
        == 0
    )


def test_buggy_urdf_and_controller_mismatch(tmp_path: Path):
    urdf = tmp_path / "bad.urdf"
    urdf.write_text(
        """<robot name="bad_bot">
        <link name="base_link">
          <inertial>
            <mass value="0.0"/>
            <inertia ixx="-0.1" ixy="0" ixz="0" iyy="0.1" iyz="0" izz="0.1"/>
          </inertial>
          <visual>
            <origin xyz="0 0 0"/>
            <geometry><mesh filename="meshes/missing.stl"/></geometry>
          </visual>
          <collision>
            <origin xyz="0 0 0.25"/>
            <geometry><box size="0.5 0.5 0.2"/></geometry>
          </collision>
        </link>
        <link name="wheel_l">
          <collision><geometry><cylinder radius="0.12" length="0.05"/></geometry></collision>
        </link>
        <link name="wheel_r">
          <collision><geometry><cylinder radius="0.12" length="0.05"/></geometry></collision>
        </link>
        <joint name="left_j" type="revolute">
          <parent link="base_link"/><child link="wheel_l"/>
          <origin xyz="0 0.25 0"/>
          <limit lower="1.0" upper="-1.0" effort="0" velocity="0"/>
        </joint>
        <joint name="right_j" type="continuous">
          <parent link="base_link"/><child link="wheel_r"/>
          <origin xyz="0 -0.25 0"/>
        </joint>
        </robot>""",
        encoding="utf-8",
    )
    ctrl = tmp_path / "ctrl.yaml"
    ctrl.write_text(
        """diff_drive:
  ros__parameters:
    left_wheel_names: ["left_j", "ghost_joint"]
    right_wheel_names: ["right_j"]
    wheel_radius: 0.08
    wheel_separation: 0.30
""",
        encoding="utf-8",
    )

    rep = audit_urdf(urdf, controllers_path=ctrl)
    kinds = {i.kind for i in rep.issues}
    assert "BAD_INERTIA" in kinds
    assert "MISSING_MESH" in kinds
    assert "VISUAL_COLLISION_DRIFT" in kinds
    assert "BAD_LIMIT" in kinds
    assert "CONTROLLER_JOINT_MISSING" in kinds
    assert "WHEEL_RADIUS_MISMATCH" in kinds
    assert "WHEEL_SEPARATION_MISMATCH" in kinds


def test_urdf_kinematics_eigen_drift_package_mesh_and_control(tmp_path: Path, monkeypatch):
    # Off-diagonal inertia is non-PD even with positive diagonal entries
    urdf = tmp_path / "kin.urdf"
    urdf.write_text(
        """<robot name="kin_bot">
        <link name="root_a">
          <inertial>
            <mass value="1.0"/>
            <inertia ixx="1.0" ixy="2.0" ixz="0" iyy="1.0" iyz="0" izz="1.0"/>
          </inertial>
          <visual>
            <origin xyz="0 0 0" rpy="0 0 0"/>
            <geometry><mesh filename="package://my_pkg/meshes/ok.stl"/></geometry>
          </visual>
          <visual>
            <origin xyz="0 0 0" rpy="0 0 0"/>
            <geometry><mesh filename="package://other_pkg/meshes/skip.stl"/></geometry>
          </visual>
          <collision>
            <origin xyz="0 0 0" rpy="0 0 0.5"/>
            <geometry><box size="0.1 0.1 0.1"/></geometry>
          </collision>
        </link>
        <link name="root_b"/>
        <link name="bogie_l"/>
        <link name="bogie_r"/>
        <link name="wheel_l"><collision><geometry><cylinder radius="0.10" length="0.05"/></geometry></collision></link>
        <link name="wheel_r"><collision><geometry><cylinder radius="0.14" length="0.05"/></geometry></collision></link>
        <joint name="jl0" type="fixed"><parent link="root_a"/><child link="bogie_l"/><origin xyz="0 0.15 0"/></joint>
        <joint name="jr0" type="fixed"><parent link="root_a"/><child link="bogie_r"/><origin xyz="0 -0.15 0"/></joint>
        <joint name="jl1" type="continuous"><parent link="bogie_l"/><child link="wheel_l"/><origin xyz="0 0.10 0"/></joint>
        <joint name="jr1" type="continuous"><parent link="bogie_r"/><child link="wheel_r"/><origin xyz="0 -0.10 0"/></joint>
        <joint name="bad_j" type="revolute">
          <parent link="root_a"/><child link="ghost_link"/>
          <origin xyz="bad 0 0"/>
          <limit lower="bad" upper="1.0" effort="1.0" velocity="1.0"/>
        </joint>
        <joint name="dup_parent" type="fixed"><parent link="root_b"/><child link="bogie_l"/></joint>
        <ros2_control name="hw" type="system">
          <joint name="ghost_ctrl_joint"/>
        </ros2_control>
        </robot>""",
        encoding="utf-8",
    )
    pkg_dir = tmp_path / "my_pkg"
    pkg_dir.mkdir()
    ctrl = tmp_path / "ctrl.yaml"
    ctrl.write_text(
        """diff_drive:
  ros__parameters:
    left_wheel_names: ["jl1"]
    right_wheel_names: ["jr1"]
    wheel_radius: 0.10
    wheel_separation: 0.30
""",
        encoding="utf-8",
    )
    rep = audit_urdf(urdf, controllers_path=ctrl, package_dir=pkg_dir)
    kinds = {i.kind for i in rep.issues}
    assert "BAD_INERTIA" in kinds
    assert "VISUAL_COLLISION_DRIFT" in kinds
    assert "MISSING_LINK" in kinds
    assert "MULTIPLE_PARENTS" in kinds
    assert "MULTIPLE_ROOTS" in kinds
    assert "BAD_ORIGIN" in kinds
    assert "BAD_LIMIT" in kinds
    assert "ROS2_CONTROL_JOINT_MISSING" in kinds
    assert "WHEEL_RADIUS_MISMATCH" in kinds
    assert "WHEEL_SEPARATION_MISMATCH" in kinds
    mesh_msgs = [i.message for i in rep.issues if i.kind == "MISSING_MESH"]
    assert any("my_pkg" in m for m in mesh_msgs)
    assert not any("other_pkg" in m for m in mesh_msgs)

    # AMENT_PREFIX_PATH fallback when package_dir is omitted
    ament = tmp_path / "ament"
    (ament / "share" / "my_pkg").mkdir(parents=True)
    monkeypatch.setenv("AMENT_PREFIX_PATH", str(ament))
    rep_ament = audit_urdf(urdf)
    assert any(i.kind == "MISSING_MESH" and "my_pkg" in i.message for i in rep_ament.issues)

    # Cycle detection
    cyc = tmp_path / "cyc.urdf"
    cyc.write_text(
        """<robot name="c">
        <link name="a"/><link name="b"/>
        <joint name="j1" type="fixed"><parent link="a"/><child link="b"/></joint>
        <joint name="j2" type="fixed"><parent link="b"/><child link="a"/></joint>
        </robot>""",
        encoding="utf-8",
    )
    assert any(i.kind == "KINEMATIC_CYCLE" for i in audit_urdf(cyc).issues)

    # Invalid controllers YAML returns exit 2
    bad_ctrl = tmp_path / "bad.yaml"
    bad_ctrl.write_text(": [unclosed", encoding="utf-8")
    assert urdf_main([str(REPO_ROOT / "examples" / "clean_bot.urdf"), "--controllers", str(bad_ctrl)]) == 2

