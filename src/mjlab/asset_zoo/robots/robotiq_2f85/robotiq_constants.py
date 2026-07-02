"""Robotiq 2F-85 constants and helpers."""

from pathlib import Path

import mujoco

from mjlab import MJLAB_SRC_PATH

ROBOTIQ_2F85_XML: Path = (
  MJLAB_SRC_PATH / "asset_zoo" / "robots" / "robotiq_2f85" / "xmls" / "2f85.xml"
)
assert ROBOTIQ_2F85_XML.exists(), f"Missing Robotiq 2F-85 MJCF at {ROBOTIQ_2F85_XML}"

ROBOTIQ_2F85_OPEN_CTRL = 0.0
ROBOTIQ_2F85_CLOSED_CTRL = 255.0


def get_assets(meshdir: str) -> dict[str, bytes]:
  asset_root = ROBOTIQ_2F85_XML.parent / "assets"
  assets: dict[str, bytes] = {}
  for asset_path in sorted(asset_root.rglob("*")):
    if not asset_path.is_file():
      continue
    relative_path = asset_path.relative_to(asset_root).as_posix()
    key = f"{meshdir}/{relative_path}" if meshdir else relative_path
    assets[key] = asset_path.read_bytes()
  return assets


def get_spec() -> mujoco.MjSpec:
  spec = mujoco.MjSpec.from_file(str(ROBOTIQ_2F85_XML))
  spec.assets.update(get_assets(spec.meshdir))
  return spec


def robotiq_2f85_ctrl_from_open_fraction(open_fraction: float) -> float:
  """Map 1=open and 0=closed to the Menagerie Robotiq raw control range."""
  clamped = min(1.0, max(0.0, open_fraction))
  return ROBOTIQ_2F85_CLOSED_CTRL * (1.0 - clamped)
