from getup_gym.common.task_registry import task_registry
from .env import Tron1WheelFoot
from .config import Tron1WheelFootCfg, Tron1WheelFootPPO

task_registry.register("Tron1WheelFoot", Tron1WheelFoot, Tron1WheelFootCfg(), Tron1WheelFootPPO())
