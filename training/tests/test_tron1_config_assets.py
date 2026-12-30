"""Verify TRON1 configuration and URDF asset resolution without requiring Isaac Gym."""

import importlib.util
from pathlib import Path

from getup_gym import GETUP_GYM_ROOT_DIR


def _load_tron1_config_module():
    cfg_path = (
        Path(GETUP_GYM_ROOT_DIR)
        / "getup_gym"
        / "envs"
        / "tron1_wheelfoot"
        / "config.py"
    )
    spec = importlib.util.spec_from_file_location("tron1_wheelfoot_config", cfg_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_tron1_urdf_asset_resolves_inside_training_package():
    cfg = _load_tron1_config_module().Tron1WheelFootCfg()
    urdf_path = Path(cfg.asset.file.format(GETUP_GYM_ROOT_DIR=GETUP_GYM_ROOT_DIR))
    assert urdf_path.is_file(), f"Expected TRON1 URDF at {urdf_path}"
    assert urdf_path.name == "robot.urdf"
    assert urdf_path.parent.parent.name == "WF_TRON1A"


def test_tron1_joint_contract_has_eight_dofs():
    cfg = _load_tron1_config_module().Tron1WheelFootCfg()
    assert cfg.env.num_actions == 8
    assert len(cfg.init_state.default_joint_angles) == 8
    assert len(cfg.control.action_scale) == 8
