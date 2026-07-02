"""Franka Emika Panda with Robotiq 2F-85 constants."""

from pathlib import Path

import mujoco
import numpy as np

from mjlab import MJLAB_SRC_PATH
from mjlab.actuator import XmlActuatorCfg
from mjlab.actuator.actuator import TransmissionType
from mjlab.asset_zoo.robots.franka_emika_panda import panda_constants
from mjlab.asset_zoo.robots.robotiq_2f85 import robotiq_constants
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

PANDA_NOHAND_XML: Path = (
  MJLAB_SRC_PATH
  / "asset_zoo"
  / "robots"
  / "franka_emika_panda"
  / "xmls"
  / "mjx_panda_nohand.xml"
)
assert PANDA_NOHAND_XML.exists(), f"Missing Panda no-hand MJCF at {PANDA_NOHAND_XML}"

ROBOTIQ_2F85_PREFIX = "robotiq_2f85/"
ROBOTIQ_MOUNT_POS = (0.0, 0.0, 0.107)
ROBOTIQ_MOUNT_QUAT = (0.9238795, 0.0, 0.0, -0.3826834)

PANDA_ROBOTIQ_ACTUATOR_CFG = XmlActuatorCfg(
  target_names_expr=("joint[1-7]",),
)
ROBOTIQ_2F85_ACTUATOR_CFG = XmlActuatorCfg(
  target_names_expr=("split",),
  transmission_type=TransmissionType.TENDON,
  command_field="position",
)

ROBOTIQ_HAND_ONLY_COLLISION = CollisionCfg(
  geom_names_expr=(r".*pad[12]$",),
  condim=3,
  priority=1,
  friction=(0.8,),
)

PANDA_ROBOTIQ_HOME_KEYFRAME = EntityCfg.InitialStateCfg(
  joint_pos={
    "joint1": 0,
    "joint2": 0.3,
    "joint3": 0,
    "joint4": -1.57079,
    "joint5": 0,
    "joint6": 2.0,
    "joint7": 0.714,
    ".*driver_joint": 0.0,
    ".*coupler_joint": 0.0,
    ".*spring_link_joint": 0.0,
    ".*follower_joint": 0.0,
  },
  joint_vel={".*": 0.0},
)

PANDA_ROBOTIQ_ARTICULATION = EntityArticulationInfoCfg(
  actuators=(PANDA_ROBOTIQ_ACTUATOR_CFG, ROBOTIQ_2F85_ACTUATOR_CFG),
  soft_joint_pos_limit_factor=0.9,
)


def _get_panda_nohand_spec() -> mujoco.MjSpec:
  spec = mujoco.MjSpec.from_file(str(PANDA_NOHAND_XML))
  spec.assets.update(panda_constants.get_assets(spec.meshdir))
  return spec


def get_spec() -> mujoco.MjSpec:
  panda_spec = _get_panda_nohand_spec()
  robotiq_spec = robotiq_constants.get_spec()

  # Preserve Robotiq's contact solver choices when attaching it to Panda.
  panda_spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
  panda_spec.option.impratio = 10

  frame = panda_spec.body("link7").add_frame()
  frame.pos[:] = np.array(ROBOTIQ_MOUNT_POS)
  frame.quat[:] = np.array(ROBOTIQ_MOUNT_QUAT)
  panda_spec.attach(robotiq_spec, prefix=ROBOTIQ_2F85_PREFIX, frame=frame)

  wrapper_spec = mujoco.MjSpec()
  wrapper_spec.option.cone = panda_spec.option.cone
  wrapper_spec.option.impratio = panda_spec.option.impratio
  mocap_body = wrapper_spec.worldbody.add_body(name="mocap_base", mocap=True)
  wrapper_spec.attach(panda_spec, prefix="", frame=mocap_body.add_frame())
  return wrapper_spec


def get_panda_robotiq_2f85_robot_cfg() -> EntityCfg:
  """Get a fresh Panda robot configuration with a Robotiq 2F-85 gripper."""
  return EntityCfg(
    init_state=PANDA_ROBOTIQ_HOME_KEYFRAME,
    collisions=(ROBOTIQ_HAND_ONLY_COLLISION,),
    spec_fn=get_spec,
    articulation=PANDA_ROBOTIQ_ARTICULATION,
  )
