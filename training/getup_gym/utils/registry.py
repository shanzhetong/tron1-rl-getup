"""Task registration for TRON1 wheel-foot fall-recovery environments."""

import isaacgym  # noqa: F401 - Isaac Gym must be imported before torch.

from getup_gym.envs.tron1_wheelfoot.env import Tron1WheelFoot
from getup_gym.envs.tron1_wheelfoot.config import (
    Tron1WheelFootCfg,
    Tron1WheelFootPPO,
)
from getup_gym.common.task_registry import task_registry

task_registry.register(
    "Tron1WheelFoot",
    Tron1WheelFoot,
    Tron1WheelFootCfg(),
    Tron1WheelFootPPO(),
)
