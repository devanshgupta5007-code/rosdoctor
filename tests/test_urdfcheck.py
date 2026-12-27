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
