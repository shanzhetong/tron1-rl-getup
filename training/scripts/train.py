"""Training script for getup_gym."""

import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("VK_ICD_FILENAMES", "/usr/share/vulkan/icd.d/nvidia_icd.json")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import isaacgym

from getup_gym.utils.registry import task_registry
from getup_gym.common.helpers import get_args


def train(args):
    env_cfg, train_cfg = task_registry.get_cfgs(name=args.task)
    env, env_cfg = task_registry.make_env(name=args.task, args=args, env_cfg=env_cfg)
    runner, train_cfg = task_registry.make_alg_runner(
        env=env, name=args.task, args=args, train_cfg=train_cfg
    )
    target_iteration = train_cfg.runner.max_iterations
    remaining_iterations = max(0, target_iteration - runner.current_learning_iteration)
    print(
        f"Training target: {target_iteration}, current: {runner.current_learning_iteration}, "
        f"remaining: {remaining_iterations}"
    )
    if remaining_iterations == 0:
        print("Training target already reached; nothing to do.")
        return
    runner.learn(num_learning_iterations=remaining_iterations, init_at_random_ep_len=True)


if __name__ == "__main__":
    args = get_args()
    train(args)
