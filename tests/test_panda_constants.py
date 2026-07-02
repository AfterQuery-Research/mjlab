"""Tests for panda_constants.py."""

import hashlib

import mujoco
import numpy as np
import pytest

from mjlab.actuator import XmlActuator
from mjlab.asset_zoo.robots import get_panda_robot_cfg
from mjlab.asset_zoo.robots.franka_emika_panda import panda_constants
from mjlab.entity import Entity
from mjlab.scene import Scene, SceneCfg
from mjlab.scripts.export_scene import ExportSceneCfg, export_scene
from mjlab.utils.string import resolve_expr

_MENAGERIE_MJX_PANDA_SHA256 = (
  "8c0f15b755f686a09f04a2cae4afa3b8444d61d3318ea36cee87cc8bb98f9098"
)


@pytest.fixture(scope="module")
def panda_entity() -> Entity:
  return Entity(panda_constants.get_panda_robot_cfg())


@pytest.fixture(scope="module")
def panda_model(panda_entity: Entity) -> mujoco.MjModel:
  return panda_entity.spec.compile()


def test_panda_xml_assets_compile() -> None:
  spec = panda_constants.get_spec()
  model = spec.compile()

  assert model.nbody > 0
  assert model.nmesh > 0
  assert model.nu == 8


def test_panda_xml_matches_menagerie_snapshot() -> None:
  digest = hashlib.sha256(panda_constants.PANDA_XML.read_bytes()).hexdigest()
  assert digest == _MENAGERIE_MJX_PANDA_SHA256


def test_panda_factory_builds_fresh_entity() -> None:
  first = Entity(get_panda_robot_cfg())
  second = Entity(get_panda_robot_cfg())

  assert first is not second
  assert first.spec is not second.spec
  assert first.spec.compile().nu == second.spec.compile().nu == 8


def test_panda_entity_metadata(panda_entity: Entity) -> None:
  assert panda_entity.is_fixed_base
  assert panda_entity.is_articulated
  assert panda_entity.is_actuated
  assert panda_entity.num_joints == 9
  assert panda_entity.num_actuators == 8
  assert panda_entity.actuator_names == tuple(f"actuator{i}" for i in range(1, 9))
  assert "gripper" in panda_entity.site_names


def test_panda_xml_actuators_are_wrapped(panda_entity: Entity) -> None:
  assert len(panda_entity.actuators) == 1
  actuator = panda_entity.actuators[0]

  assert isinstance(actuator, XmlActuator)
  assert actuator.command_field == "position"
  assert actuator._target_names == [
    "joint1",
    "joint2",
    "joint3",
    "joint4",
    "joint5",
    "joint6",
    "joint7",
    "finger_joint1",
  ]


def test_panda_keyframe_joint_positions(
  panda_entity: Entity, panda_model: mujoco.MjModel
) -> None:
  key = panda_model.key("init_state")
  expected_joint_pos = panda_constants.HOME_KEYFRAME.joint_pos
  assert expected_joint_pos is not None
  expected_values = resolve_expr(expected_joint_pos, panda_entity.joint_names, 0.0)

  for joint_name, expected_value in zip(
    panda_entity.joint_names, expected_values, strict=True
  ):
    joint = panda_model.joint(joint_name)
    qpos_idx = joint.qposadr[0]
    np.testing.assert_allclose(
      key.qpos[qpos_idx],
      expected_value,
      rtol=1e-5,
      err_msg=f"Joint {joint_name} position mismatch.",
    )


def test_panda_hand_only_collision_default(panda_model: mujoco.MjModel) -> None:
  enabled_names = {
    panda_model.geom(i).name
    for i in range(panda_model.ngeom)
    if panda_model.geom(i).contype or panda_model.geom(i).conaffinity
  }

  assert enabled_names == {
    "hand_capsule",
    "left_finger_pad",
    "right_finger_pad",
  }


def test_panda_scene_compiles() -> None:
  scene = Scene(SceneCfg(entities={"robot": get_panda_robot_cfg()}), device="cpu")
  model = scene.spec.compile()

  assert isinstance(model, mujoco.MjModel)
  assert model.nu == 8


def test_panda_export_scene_alias(tmp_path) -> None:
  output_dir = tmp_path / "panda_export"

  export_scene(ExportSceneCfg(target="panda", output_dir=str(output_dir)))

  assert (output_dir / "scene.xml").exists()
  assert any((output_dir / "assets").iterdir())
