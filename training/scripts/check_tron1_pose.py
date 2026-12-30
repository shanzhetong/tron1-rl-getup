"""Preview Tron1 static standing poses without loading a policy."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import isaacgym  # noqa: F401 - Isaac Gym must be imported before torch.
import torch
from isaacgym import gymapi, gymutil
from isaacgym import gymtorch

from getup_gym.utils.registry import task_registry


def get_args():
    custom_parameters = [
        {"name": "--task", "type": str, "default": "Tron1WheelFoot", "help": "Task name"},
        {"name": "--num_envs", "type": int, "default": 9, "help": "Number of preview robots"},
        {"name": "--hip", "type": float, "default": 0.4, "help": "Hip pitch target angle"},
        {"name": "--knee", "type": float, "default": -0.8, "help": "Knee pitch target angle"},
        {"name": "--abad", "type": float, "default": 0.0, "help": "Ab/adduction target angle"},
        {"name": "--right_hip", "type": float, "default": None, "help": "Right hip angle override"},
        {"name": "--right_knee", "type": float, "default": None, "help": "Right knee angle override"},
        {"name": "--right_abad", "type": float, "default": None, "help": "Right ab/adduction angle override"},
        {"name": "--base_height", "type": float, "default": 0.75, "help": "Initial base height"},
        {"name": "--steps", "type": int, "default": 20000, "help": "Simulation steps to preview"},
        {"name": "--fix_base", "action": "store_true", "default": False, "help": "Fix base link for geometry preview"},
        {"name": "--disable_gravity", "action": "store_true", "default": False, "help": "Disable gravity for geometry preview"},
        {"name": "--rl_device", "type": str, "default": "cuda:0", "help": "Compatibility arg"},
    ]
    args = gymutil.parse_arguments(
        description="Tron1 static pose preview",
        headless=False,
        custom_parameters=custom_parameters,
    )
    args.physics_engine = gymapi.SIM_PHYSX
    args.headless = False
    return args


def configure_pose(env_cfg, args):
    env_cfg.env.num_envs = args.num_envs
    env_cfg.env.num_envs_teacher = 0
    env_cfg.terrain.mesh_type = "plane"
    env_cfg.terrain.curriculum = False
    env_cfg.terrain.num_rows = 1
    env_cfg.terrain.num_cols = 1
    env_cfg.noise.add_noise = False
    env_cfg.domain_rand.randomize_friction = False
    env_cfg.domain_rand.push_robots = False
    env_cfg.domain_rand.randomize_force_push = False
    env_cfg.rewards.curriculum.using_pull_up = False
    env_cfg.asset.fix_base_link = args.fix_base
    env_cfg.asset.disable_gravity = args.disable_gravity

    env_cfg.init_state.pos = [0.0, 0.0, args.base_height]
    env_cfg.init_state.rot = [0.0, 0.0, 0.0, 1.0]
    env_cfg.init_state.lin_vel = [0.0, 0.0, 0.0]
    env_cfg.init_state.ang_vel = [0.0, 0.0, 0.0]

    right_abad = args.abad if args.right_abad is None else args.right_abad
    right_hip = args.hip if args.right_hip is None else args.right_hip
    right_knee = args.knee if args.right_knee is None else args.right_knee

    env_cfg.init_state.default_joint_angles.update(
        {
            "abad_L_Joint": args.abad,
            "hip_L_Joint": args.hip,
            "knee_L_Joint": args.knee,
            "wheel_L_Joint": 0.0,
            "abad_R_Joint": right_abad,
            "hip_R_Joint": right_hip,
            "knee_R_Joint": right_knee,
            "wheel_R_Joint": 0.0,
        }
    )

    env_cfg.commands.ranges.lin_vel_x = [0.0, 0.0]
    env_cfg.commands.ranges.lin_vel_y = [0.0, 0.0]
    env_cfg.commands.ranges.ang_vel_yaw = [0.0, 0.0]


def print_pose_summary(env, step):
    base_height = torch.mean(env.root_states[:, 2].unsqueeze(1) - env.measured_heights, dim=1)
    up_dot = -env.projected_gravity[:, 2]
    feet_x_diff = torch.abs(env.feet_state[:, 0, 0] - env.feet_state[:, 1, 0])
    feet_y_dist = torch.abs(env.feet_state[:, 0, 1] - env.feet_state[:, 1, 1])
    wheel_speed = torch.mean(torch.abs(env.dof_vel[:, [3, 7]]))
    dof_mean = torch.mean(env.dof_pos, dim=0)

    print(
        f"step={step:06d} "
        f"base_h={base_height.mean().item():.3f} "
        f"up={up_dot.mean().item():.3f} "
        f"feet_x_diff={feet_x_diff.mean().item():.3f} "
        f"feet_y_dist={feet_y_dist.mean().item():.3f} "
        f"wheel_speed={wheel_speed.item():.3f}"
    )
    print("mean dof:", " ".join(f"{v:.3f}" for v in dof_mean.detach().cpu().tolist()))


def apply_static_pose(env, args):
    env.root_states[:, :3] = env.env_origins
    env.root_states[:, 2] += args.base_height
    env.root_states[:, 3:7] = torch.tensor(
        [0.0, 0.0, 0.0, 1.0], device=env.device, dtype=env.root_states.dtype
    )
    env.root_states[:, 7:13] = 0.0

    env.dof_pos[:] = env.default_dof_pos
    env.dof_vel[:] = 0.0
    env.actions[:] = 0.0
    env.last_actions[:] = 0.0
    env.last_last_action[:] = 0.0
    env.reset_buf[:] = 0
    env.episode_length_buf[:] = 0

    env.gym.set_actor_root_state_tensor(env.sim, gymtorch.unwrap_tensor(env.root_states))
    env.gym.set_dof_state_tensor(env.sim, gymtorch.unwrap_tensor(env.dof_state))
    env.gym.refresh_actor_root_state_tensor(env.sim)
    env.gym.refresh_dof_state_tensor(env.sim)
    env.gym.refresh_rigid_body_state_tensor(env.sim)
    env.gym.refresh_net_contact_force_tensor(env.sim)


def main():
    args = get_args()
    env_cfg, _ = task_registry.get_cfgs(name=args.task)
    configure_pose(env_cfg, args)

    env, _ = task_registry.make_env(name=args.task, args=args, env_cfg=env_cfg)
    apply_static_pose(env, args)
    actions = torch.zeros((env.num_envs, env.num_actions), device=env.device)

    print(
        "Previewing Tron1 pose: "
        f"left=({args.abad}, {args.hip}, {args.knee}), "
        f"right=({args.right_abad if args.right_abad is not None else args.abad}, "
        f"{args.right_hip if args.right_hip is not None else args.hip}, "
        f"{args.right_knee if args.right_knee is not None else args.knee}), "
        f"base_height={args.base_height}, fix_base={args.fix_base}, "
        f"disable_gravity={args.disable_gravity}"
    )
    print("Close the Isaac Gym window or press Ctrl+C in the terminal to stop.")

    for step in range(args.steps):
        env.step(actions)
        if step % 240 == 0:
            print_pose_summary(env, step)


if __name__ == "__main__":
    main()
