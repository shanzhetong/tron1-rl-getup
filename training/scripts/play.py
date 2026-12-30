"""Play / evaluation script for getup_gym."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import isaacgym  # noqa: F401 - Isaac Gym must be imported before torch.

from getup_gym.utils.registry import task_registry
from getup_gym.common.helpers import get_args
from getup_gym.common.checkpoint_loader import load_checkpoints_from_dir
import torch
import numpy as np


class TorqueStats:
    """Collect torque usage statistics during play/evaluation."""

    def __init__(self, env, rated_torque=30.0, print_interval=240):
        self.env = env
        self.rated_torque = rated_torque
        self.print_interval = print_interval
        self.joint_names = list(getattr(env, "dof_names", []))
        self.num_dofs = len(self.joint_names)
        self.reset()

    def reset(self):
        device = self.env.device
        self.steps = 0
        self.samples = 0
        self.max_abs = torch.zeros(self.num_dofs, device=device)
        self.sum_abs = torch.zeros(self.num_dofs, device=device)
        self.rated_exceed = torch.zeros(self.num_dofs, device=device)
        self.soft_exceed = torch.zeros(self.num_dofs, device=device)
        self.peak95_exceed = torch.zeros(self.num_dofs, device=device)

    def update(self):
        if self.num_dofs == 0 or not hasattr(self.env, "torques"):
            return

        torque_abs = torch.abs(self.env.torques.detach())
        torque_limits = self.env.torque_limits.detach().unsqueeze(0)
        soft_ratio = getattr(self.env.cfg.rewards, "soft_torque_limit", 0.8)
        soft_limits = torque_limits * soft_ratio

        self.steps += 1
        self.samples += torque_abs.shape[0]
        self.max_abs = torch.maximum(self.max_abs, torch.max(torque_abs, dim=0).values)
        self.sum_abs += torch.sum(torque_abs, dim=0)
        self.rated_exceed += torch.sum(torque_abs > self.rated_torque, dim=0)
        self.soft_exceed += torch.sum(torque_abs > soft_limits, dim=0)
        self.peak95_exceed += torch.sum(torque_abs > torque_limits * 0.95, dim=0)

        if self.print_interval > 0 and self.steps % self.print_interval == 0:
            self.print_summary(prefix=f"[torque step {self.steps}]")

    def print_summary(self, prefix="[torque summary]"):
        if self.samples == 0 or self.num_dofs == 0:
            print(f"{prefix} no torque samples collected")
            return

        mean_abs = self.sum_abs / self.samples
        rated_pct = self.rated_exceed / self.samples * 100.0
        soft_pct = self.soft_exceed / self.samples * 100.0
        peak95_pct = self.peak95_exceed / self.samples * 100.0
        torque_limits = self.env.torque_limits.detach()
        soft_ratio = getattr(self.env.cfg.rewards, "soft_torque_limit", 0.8)

        print(
            f"{prefix} samples={self.samples} rated>{self.rated_torque:.1f}Nm, "
            f"soft>{soft_ratio:.2f}*limit, peak95>0.95*limit"
        )
        print("joint                    limit   mean_abs    max_abs  >rated%   >soft%  >peak95%")
        for i, name in enumerate(self.joint_names):
            print(
                f"{name:22s} "
                f"{torque_limits[i].item():7.2f} "
                f"{mean_abs[i].item():10.2f} "
                f"{self.max_abs[i].item():9.2f} "
                f"{rated_pct[i].item():8.2f} "
                f"{soft_pct[i].item():8.2f} "
                f"{peak95_pct[i].item():9.2f}"
            )


class GetupSuccessStats:
    """Track a sustained, assistance-free get-up success criterion."""

    def __init__(
        self,
        env,
        min_base_height=0.60,
        min_up_projection=0.75,
        max_angular_speed=1.0,
        sustain_time=0.5,
        print_interval=240,
    ):
        self.env = env
        self.min_base_height = min_base_height
        self.min_up_projection = min_up_projection
        self.max_angular_speed = max_angular_speed
        self.sustain_steps = max(1, int(round(sustain_time / env.dt)))
        self.print_interval = print_interval
        self.steps = 0
        self.episode_steps = torch.zeros(
            env.num_envs, dtype=torch.long, device=env.device
        )
        self.consecutive = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self.current_success = torch.zeros(
            env.num_envs, dtype=torch.bool, device=env.device
        )
        self.first_success_step = torch.full(
            (env.num_envs,), -1, dtype=torch.long, device=env.device
        )
        self.completed_episodes = 0
        self.successful_episodes = 0
        self.success_time_sum = 0.0
        self.success_time_max = 0.0

    def update(self, dones):
        dones = dones.view(-1).bool()
        base_height = torch.mean(
            self.env.root_states[:, 2].unsqueeze(1) - self.env.measured_heights,
            dim=1,
        )
        upright = (
            (base_height >= self.min_base_height)
            & (-self.env.projected_gravity[:, 2] >= self.min_up_projection)
        )
        angularly_stable = (
            torch.linalg.vector_norm(self.env.base_ang_vel, dim=1)
            <= self.max_angular_speed
        )
        wheel_contact = torch.all(
            self.env.contact_forces[:, self.env.feet_indices, 2] > 1.0,
            dim=1,
        )
        assistance_free = self.env.force_scale <= 1.0e-3
        candidate = (
            upright
            & angularly_stable
            & wheel_contact
            & assistance_free
            & ~dones
        )

        self.steps += 1
        self.episode_steps += 1
        self.consecutive = torch.where(
            candidate, self.consecutive + 1, torch.zeros_like(self.consecutive)
        )
        newly_successful = (
            (self.consecutive >= self.sustain_steps) & ~self.current_success
        )
        self.first_success_step[newly_successful] = self.episode_steps[
            newly_successful
        ]
        self.current_success |= newly_successful

        if torch.any(dones):
            successful_done = dones & self.current_success
            completed = int(dones.sum().item())
            successful = int(successful_done.sum().item())
            self.completed_episodes += completed
            self.successful_episodes += successful
            if successful > 0:
                success_times = (
                    self.first_success_step[successful_done].float() * self.env.dt
                )
                self.success_time_sum += success_times.sum().item()
                self.success_time_max = max(
                    self.success_time_max, success_times.max().item()
                )

            self.episode_steps[dones] = 0
            self.consecutive[dones] = 0
            self.current_success[dones] = False
            self.first_success_step[dones] = -1

        if self.print_interval > 0 and self.steps % self.print_interval == 0:
            self.print_summary(prefix=f"[getup step {self.steps}]")

    def print_summary(self, prefix="[getup summary]"):
        active_success = int(self.current_success.sum().item())
        if self.successful_episodes > 0:
            mean_time = self.success_time_sum / self.successful_episodes
            timing = (
                f"mean_time={mean_time:.2f}s "
                f"max_time={self.success_time_max:.2f}s"
            )
        else:
            timing = "mean_time=n/a max_time=n/a"
        if self.completed_episodes > 0:
            success_rate = 100.0 * self.successful_episodes / self.completed_episodes
            completed = (
                f"completed_success={self.successful_episodes}/"
                f"{self.completed_episodes} ({success_rate:.1f}%)"
            )
        else:
            completed = "completed_success=0/0 (n/a)"
        print(
            f"{prefix} {completed} active_sustained="
            f"{active_success}/{self.env.num_envs} {timing}"
        )


def play(args):
    env_cfg, train_cfg = task_registry.get_cfgs(name=args.task)

    # Override for evaluation
    env_cfg.env.num_envs = min(env_cfg.env.num_envs, 50)
    env_cfg.env.num_envs_teacher = 0
    env_cfg.terrain.num_rows = 1
    env_cfg.terrain.num_cols = 5
    env_cfg.terrain.curriculum = False
    env_cfg.noise.add_noise = True
    env_cfg.domain_rand.randomize_friction = True
    env_cfg.domain_rand.push_robots = True
    env_cfg.rewards.curriculum.using_pull_up = False
    env_cfg.terrain.mesh_type = "plane"
    env_cfg.commands.ranges.lin_vel_x = [0.0, 0.0]
    env_cfg.commands.ranges.ang_vel_yaw = [0.0, 0.0]
    env_cfg.commands.ranges.lin_vel_y = [0.0, 0.0]

    env, _ = task_registry.make_env(name=args.task, args=args, env_cfg=env_cfg)
    obs = env.get_observations()
    teacher_obs = env.get_teacher_encoder_observations()
    student_obs = env.get_student_encoder_observations()
    actions = torch.zeros((env.num_envs, env.num_actions), device=env.device)
    obs, _, teacher_obs, student_obs, rews, dones, infos = env.step(actions.detach())

    if getattr(args, "checkpoint_dir", None):
        train_cfg.runner.resume = False
        ppo_runner, _ = task_registry.make_alg_runner(
            env=env, name=args.task, args=args, train_cfg=train_cfg, log_root=None
        )
        loaded = load_checkpoints_from_dir(ppo_runner, args.checkpoint_dir, load_optimizer=False)
        print(f"Loaded standalone checkpoints from {args.checkpoint_dir}: {loaded}")
    else:
        train_cfg.runner.resume = True
        ppo_runner, _ = task_registry.make_alg_runner(
            env=env, name=args.task, args=args, train_cfg=train_cfg
        )
    # Runner loading restores the training iteration after the environment's
    # initial reset. Reset again so evaluation starts from the checkpoint's
    # reset curriculum instead of iteration-zero poses.
    env.reset()
    obs = env.get_observations()
    teacher_obs = env.get_teacher_encoder_observations()
    student_obs = env.get_student_encoder_observations()
    policy = ppo_runner.get_inference_policy(device=env.device)
    encoder_policy, inference_mode = ppo_runner.get_encoder_inference_policy(device=env.device)

    print("Running policy...")
    torque_stats = TorqueStats(env)
    success_stats = GetupSuccessStats(env)
    try:
        for _ in range(10 * int(env.max_episode_length)):
            if inference_mode == "CTS" and encoder_policy is not None:
                zt = encoder_policy(student_obs)["zt"]
                obs_input = torch.cat((zt, obs), dim=-1)
            else:
                obs_input = obs
            actions = policy(obs_input.detach())
            obs, _, teacher_obs, student_obs, rews, dones, infos = env.step(actions.detach())
            torque_stats.update()
            success_stats.update(dones)
    except KeyboardInterrupt:
        print("\nPlay interrupted by user.")
    finally:
        torque_stats.print_summary()
        success_stats.print_summary()


if __name__ == "__main__":
    args = get_args()
    play(args)
