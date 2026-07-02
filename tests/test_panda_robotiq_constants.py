"""Tests for panda_robotiq_constants.py."""

import hashlib

import mujoco
import numpy as np
import pytest

from mjlab.actuator import XmlActuator
from mjlab.actuator.actuator import TransmissionType
from mjlab.asset_zoo.robots import get_panda_robotiq_2f85_robot_cfg
from mjlab.asset_zoo.robots.franka_emika_panda import panda_robotiq_constants
from mjlab.asset_zoo.robots.robotiq_2f85 import robotiq_constants
from mjlab.entity import Entity
from mjlab.scene import Scene, SceneCfg
from mjlab.scripts.export_scene import ExportSceneCfg, export_scene

_MENAGERIE_MJX_PANDA_NOHAND_SHA256 = (
  "92a6ff0be23a90f3a5888e57067f0ecad1b2bda95c58aa30c4284750da97d075"
)
_MENAGERIE_ROBOTIQ_2F85_SHA256 = (
  "d48aca5f9151798ffd38111ce4e8b2081f3ec2d4f525161b33643451580010de"
)


@pytest.fixture(scope="module")
def panda_robotiq_entity() -> Entity:
  return Entity(panda_robotiq_constants.get_panda_robotiq_2f85_robot_cfg())


@pytest.fixture(scope="module")
def panda_robotiq_model(panda_robotiq_entity: Entity) -> mujoco.MjModel:
  return panda_robotiq_entity.spec.compile()


def test_panda_robotiq_vendor_xml_matches_menagerie_snapshot() -> None:
  panda_digest = hashlib.sha256(
    panda_robotiq_constants.PANDA_NOHAND_XML.read_bytes()
  ).hexdigest()
  robotiq_digest = hashlib.sha256(
    robotiq_constants.ROBOTIQ_2F85_XML.read_bytes()
  ).hexdigest()

  assert panda_digest == _MENAGERIE_MJX_PANDA_NOHAND_SHA256
  assert robotiq_digest == _MENAGERIE_ROBOTIQ_2F85_SHA256


@pytest.mark.parametrize(
  "open_fraction,expected",
  [
    (1.0, robotiq_constants.ROBOTIQ_2F85_OPEN_CTRL),
    (0.5, 127.5),
    (0.0, robotiq_constants.ROBOTIQ_2F85_CLOSED_CTRL),
    (2.0, robotiq_constants.ROBOTIQ_2F85_OPEN_CTRL),
    (-1.0, robotiq_constants.ROBOTIQ_2F85_CLOSED_CTRL),
  ],
)
def test_robotiq_open_fraction_helper(open_fraction: float, expected: float) -> None:
  assert robotiq_constants.robotiq_2f85_ctrl_from_open_fraction(open_fraction) == expected


def test_panda_robotiq_xml_assets_compile() -> None:
  model = panda_robotiq_constants.get_spec().compile()

  assert model.nbody > 0
  assert model.nmesh > 0
  assert model.nu == 8
  assert model.ntendon == 1
  assert "robotiq_2f85/pinch" in {model.site(i).name for i in range(model.nsite)}


def test_panda_robotiq_entity_metadata(panda_robotiq_entity: Entity) -> None:
  assert panda_robotiq_entity.is_fixed_base
  assert panda_robotiq_entity.is_mocap
  assert panda_robotiq_entity.is_articulated
  assert panda_robotiq_entity.is_actuated
  assert panda_robotiq_entity.num_joints == 15
  assert panda_robotiq_entity.num_actuators == 8
  assert panda_robotiq_entity.num_tendons == 1
  assert panda_robotiq_entity.tendon_names == ("split",)
  assert "pinch" in panda_robotiq_entity.site_names


def test_panda_robotiq_xml_actuators_are_wrapped(
  panda_robotiq_entity: Entity,
) -> None:
  assert len(panda_robotiq_entity.actuators) == 2
  arm_actuator, gripper_actuator = panda_robotiq_entity.actuators

  assert isinstance(arm_actuator, XmlActuator)
  assert arm_actuator.command_field == "position"
  assert arm_actuator._target_names == [
    "joint1",
    "joint2",
    "joint3",
    "joint4",
    "joint5",
    "joint6",
    "joint7",
  ]

  assert isinstance(gripper_actuator, XmlActuator)
  assert gripper_actuator.cfg.transmission_type == TransmissionType.TENDON
  assert gripper_actuator.command_field == "position"
  assert gripper_actuator._target_names == ["split"]


def _settled_pad_distance(model: mujoco.MjModel, ctrl: float) -> float:
  data = mujoco.MjData(model)
  mujoco.mj_resetDataKeyframe(model, data, 0)
  data.ctrl[-1] = ctrl
  for _ in range(1000):
    data.ctrl[-1] = ctrl
    mujoco.mj_step(model, data)
  mujoco.mj_forward(model, data)
  left_pad = data.body(_body_name_ending(model, "left_pad")).xpos
  right_pad = data.body(_body_name_ending(model, "right_pad")).xpos
  return float(np.linalg.norm(left_pad - right_pad))


def _body_name_ending(model: mujoco.MjModel, suffix: str) -> str:
  for body_id in range(model.nbody):
    body_name = model.body(body_id).name
    if body_name.endswith(suffix):
      return body_name
  raise AssertionError(f"Missing body ending with {suffix!r}")


def test_panda_robotiq_gripper_opens_and_closes(
  panda_robotiq_model: mujoco.MjModel,
) -> None:
  open_distance = _settled_pad_distance(
    panda_robotiq_model, robotiq_constants.ROBOTIQ_2F85_OPEN_CTRL
  )
  closed_distance = _settled_pad_distance(
    panda_robotiq_model, robotiq_constants.ROBOTIQ_2F85_CLOSED_CTRL
  )

  assert open_distance > 0.09
  assert closed_distance < 0.03
  assert open_distance > closed_distance


def test_panda_robotiq_scene_compiles() -> None:
  scene = Scene(
    SceneCfg(entities={"robot": get_panda_robotiq_2f85_robot_cfg()}),
    device="cpu",
  )
  model = scene.spec.compile()

  assert isinstance(model, mujoco.MjModel)
  assert model.nu == 8
  assert _settled_pad_distance(model, robotiq_constants.ROBOTIQ_2F85_OPEN_CTRL) > 0.09
  assert _settled_pad_distance(model, robotiq_constants.ROBOTIQ_2F85_CLOSED_CTRL) < 0.03


def test_panda_robotiq_export_scene_alias(tmp_path) -> None:
  output_dir = tmp_path / "panda_robotiq_export"

  export_scene(
    ExportSceneCfg(target="panda_robotiq_2f85", output_dir=str(output_dir))
  )

  assert (output_dir / "scene.xml").exists()
  assert any((output_dir / "assets").iterdir())

  exported_model = mujoco.MjSpec.from_file(str(output_dir / "scene.xml")).compile()
  assert exported_model.nu == 8
  assert _settled_pad_distance(
    exported_model, robotiq_constants.ROBOTIQ_2F85_OPEN_CTRL
  ) > 0.09
  assert _settled_pad_distance(
    exported_model, robotiq_constants.ROBOTIQ_2F85_CLOSED_CTRL
  ) < 0.03
