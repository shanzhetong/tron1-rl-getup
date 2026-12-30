import isaacgym
import torch
from isaacgym import gymtorch
from isaacgym.torch_utils import (
    get_axis_params,
    quat_apply,
    quat_rotate_inverse,
    to_torch,
)
from getup_gym.common.math_utils import torch_rand_float

from getup_gym.envs.legged_robot import LeggedRobot
from getup_gym.envs.tron1_wheelfoot.config import Tron1WheelFootCfg
from getup_gym.common.rewards_init import reward_register
from getup_gym.reset_curriculum import linear_curriculum_fraction


class Tron1WheelFoot(LeggedRobot):
    """Tron1 WheelFoot: 8-DOF bipedal wheeled robot for fall recovery."""

    def __init__(self, cfg: Tron1WheelFootCfg, sim_params, physics_engine, sim_device, headless):
        if getattr(cfg.env, "num_envs_teacher", 0) >= cfg.env.num_envs:
            cfg.env.num_envs_teacher = int(cfg.env.num_envs * 0.75)

        # Ensure config compatibility with LeggedRobot which expects observation_stack
        if not hasattr(cfg.env, "observation_stack"):
            class ObservationStack:
                add_time_number = getattr(getattr(cfg.env, "myself_setting", None), "add_time_number", 5)
                max_change_angel = getattr(getattr(cfg.env, "myself_setting", None), "max_change_angel", 0.1)
                pitch_theta_setting = getattr(getattr(cfg.env, "myself_setting", None), "pitch_theta_setting", 0.0)
            cfg.env.observation_stack = ObservationStack()
        if not hasattr(cfg, "observation_stack"):
            cfg.observation_stack = cfg.env.observation_stack

        super().__init__(cfg, sim_params, physics_engine, sim_device, headless)
        self._init_second_leg_pose_curriculum()
        self._init_pd_randomization()
        self.unactuated_time = self.cfg.env.unactuated_timesteps * 0.02 / self.dt

    def _init_second_leg_pose_curriculum(self):
        cfg = getattr(self.cfg.init_state, "second_leg_pose_curriculum", None)
        self.second_leg_pose = None
        if cfg is None or not getattr(cfg, "enabled", False):
            return

        if list(cfg.joint_order) != list(self.dof_names):
            raise ValueError(
                "second_leg_pose_curriculum.joint_order does not match the loaded asset: "
                f"configured={list(cfg.joint_order)}, asset={list(self.dof_names)}"
            )
        if len(cfg.dof_pose) != self.num_dof:
            raise ValueError(
                f"second_leg_pose_curriculum.dof_pose must contain {self.num_dof} values"
            )
        if not 0.0 <= cfg.start_fraction <= cfg.end_fraction <= 1.0:
            raise ValueError(
                "second-leg reset fractions must satisfy "
                "0 <= start_fraction <= end_fraction <= 1"
            )

        self.second_leg_pose = to_torch(
            cfg.dof_pose, device=self.device, dtype=torch.float
        )
        if torch.any(self.second_leg_pose < self.dof_pos_limits[:, 0]) or torch.any(
            self.second_leg_pose > self.dof_pos_limits[:, 1]
        ):
            raise ValueError("The second-leg reset pose is outside the joint limits")

    def _second_leg_pose_fraction(self, iteration):
        cfg = getattr(self.cfg.init_state, "second_leg_pose_curriculum", None)
        if cfg is None or not getattr(cfg, "enabled", False):
            return 0.0
        return linear_curriculum_fraction(
            iteration,
            cfg.start_epoch,
            cfg.end_epoch,
            cfg.start_fraction,
            cfg.end_fraction,
        )

    def _init_pd_randomization(self):
        """Make PD gains per-environment so domain randomization can affect each env."""
        self.p_gains_nominal = self.p_gains.clone()
        self.d_gains_nominal = self.d_gains.clone()
        self.p_gains = self.p_gains_nominal.unsqueeze(0).repeat(self.num_envs, 1)
        self.d_gains = self.d_gains_nominal.unsqueeze(0).repeat(self.num_envs, 1)

        self.p_gains_low = self.p_gains_nominal.clone()
        self.p_gains_high = self.p_gains_nominal.clone()
        self.d_gains_low = self.d_gains_nominal.clone()
        self.d_gains_high = self.d_gains_nominal.clone()

        kp_range = getattr(self.cfg.domain_rand, "kp_range", {})
        kd_range = getattr(self.cfg.domain_rand, "kd_range", {})
        joint_control_name = list(self.cfg.control.control_type.keys())
        for j in range(self.num_dofs):
            joint_control_j = j if j < self.num_dofs / 2 else j - int(self.num_dofs / 2)
            joint_name = joint_control_name[joint_control_j]
            if joint_name in kp_range:
                self.p_gains_low[j] = kp_range[joint_name][0]
                self.p_gains_high[j] = kp_range[joint_name][1]
            if joint_name in kd_range:
                self.d_gains_low[j] = kd_range[joint_name][0]
                self.d_gains_high[j] = kd_range[joint_name][1]

        if getattr(self.cfg.domain_rand, "randomize_pd", False):
            self._reset_pd_params(torch.arange(self.num_envs, device=self.device))

    def _reset_pd_params(self, env_ids):
        if len(env_ids) == 0:
            return
        shape = (len(env_ids), self.num_dofs)
        kp_rand = torch.rand(shape, device=self.device)
        kd_rand = torch.rand(shape, device=self.device)
        self.p_gains[env_ids] = (
            self.p_gains_low.unsqueeze(0)
            + kp_rand * (self.p_gains_high - self.p_gains_low).unsqueeze(0)
        )
        self.d_gains[env_ids] = (
            self.d_gains_low.unsqueeze(0)
            + kd_rand * (self.d_gains_high - self.d_gains_low).unsqueeze(0)
        )

    def reset_idx(self, env_ids):
        if len(env_ids) == 0:
            return
        super().reset_idx(env_ids)
        if getattr(self.cfg.domain_rand, "randomize_pd", False):
            self._reset_pd_params(env_ids)

    def compute_observations_without_noise(self):
        """Computes observations"""
        left_leg_pos = self.dof_pos[:, 0:3]
        right_leg_pos = self.dof_pos[:, 4:7]

        commands = self.commands[:, :3] * self.commands_scale[:3]
        if self.cfg.commands.heading_command:
            commands = self.commands[:, :5] * self.commands_scale[:5]
        if self.cfg.commands.base_height_command:
            base_height_dim = self.cfg.commands.num_commands - 1
            commands = self.commands[:, :base_height_dim] * self.commands_scale[:base_height_dim]

        base_height = torch.mean(self.root_states[:, 2].unsqueeze(1) - self.measured_heights, dim=1)

        self.obs_buf = torch.cat(
            (
                # self.base_lin_vel * self.obs_scales.lin_vel,
                self.base_lin_vel * self.obs_scales.lin_vel * 0,
                self.base_ang_vel * self.obs_scales.ang_vel,
                self.projected_gravity,
                commands,
                (left_leg_pos - self.default_dof_pos[:, 0:3]) * self.obs_scales.dof_pos,
                (right_leg_pos - self.default_dof_pos[:, 4:7]) * self.obs_scales.dof_pos,
                self.dof_vel * self.obs_scales.dof_vel,
                self.actions,
            ),
            dim=-1,
        )

    def compute_observations(self):
        """add noise to observation"""
        self.compute_observations_without_noise()
        self.compute_privileged_observations()
        self.compute_teacher_encoder_observations()
        if self.add_noise:
            self.obs_buf += (2 * torch.rand_like(self.obs_buf) - 1) * self.noise_scale_vec
        if (
            (self.common_step_counter - 1) / 24 - 1 > self.cfg.rewards.delays.delay_start_epochs
        ) & self.cfg.rewards.delays.using_delay_action:
            self.obs_buf *= self.real_episode_length_buf.unsqueeze(1) > self.unactuated_time
        self.last_observations_save()
        self.compute_student_encoder_observations()
        return self.obs_buf

    def compute_privileged_observations(self):
        base_height = torch.mean(
            self.root_states[:, 2].unsqueeze(1) - self.measured_heights, dim=1
        ).unsqueeze(1)
        if self.cfg.terrain.measure_heights:
            heights = (
                torch.clip(
                    self.root_states[:, 2].unsqueeze(1) - 0.5 - self.measured_heights,
                    -1.0,
                    1.0,
                )
                * self.obs_scales.height_measurements
            )
            self.privileged_obs_buf = torch.cat(
                (
                    self.obs_buf,
                    heights,
                    base_height,
                ),
                dim=1,
            )
            self.privileged_obs_buf[:, 0:3] = self.base_lin_vel * self.obs_scales.lin_vel
            if (
                (self.common_step_counter - 1) / 24 - 1 > self.cfg.rewards.delays.delay_start_epochs
            ) & self.cfg.rewards.delays.using_delay_action:
                self.privileged_obs_buf *= (
                    self.real_episode_length_buf.unsqueeze(1) > self.unactuated_time
                )

    def compute_teacher_encoder_observations(self):
        "computer the teacher encoder's observations "
        if self.cfg.terrain.measure_heights:
            heights = (
                torch.clip(
                    self.root_states[:, 2].unsqueeze(1) - 0.5 - self.measured_heights,
                    -1.0,
                    1.0,
                )
                * self.obs_scales.height_measurements
            )

        ContactForce_lwheel = self.contact_forces[:, self.feet_indices[0], :3]
        ContactForce_rwheel = self.contact_forces[:, self.feet_indices[1], :3]

        base_height = torch.mean(
            self.root_states[:, 2].unsqueeze(1) - self.measured_heights, dim=1
        ).unsqueeze(1)

        teacher_encoder_observations = torch.cat(
            [
                ContactForce_lwheel,
                ContactForce_rwheel,
                base_height * 0.4,
                self.root_states,
            ],
            dim=-1,
        )
        self.teacher_encoder_obs_buf = teacher_encoder_observations
        if (
            (self.common_step_counter - 1) / 24 - 1 > self.cfg.rewards.delays.delay_start_epochs
        ) & self.cfg.rewards.delays.using_delay_action:
            self.teacher_encoder_obs_buf *= (
                self.real_episode_length_buf.unsqueeze(1) > self.unactuated_time
            )

    def compute_student_encoder_observations(self):
        "compute the student encoder's observations"
        self.lotstime_obs = self.observations_stack[0]
        for i in range(self.cfg.env.myself_setting.add_time_number - 1):
            self.lotstime_obs = torch.cat(
                (
                    self.lotstime_obs,
                    self.observations_stack[i + 1],
                ),
                dim=1,
            )
        student_encoder_observations = self.lotstime_obs
        self.student_encoder_obs_buf = student_encoder_observations
        if (
            (self.common_step_counter - 1) / 24 - 1 > self.cfg.rewards.delays.delay_start_epochs
        ) & self.cfg.rewards.delays.using_delay_action:
            self.student_encoder_obs_buf *= (
                self.real_episode_length_buf.unsqueeze(1) > self.unactuated_time
            )

    def _reward_update(self):
        # 第一段：整体只有轮子受力
        reward_1 = torch.norm(self.contact_forces[:, 0, :], dim=-1) > 10
        # 第二段：站立到0.4m
        base_height = torch.mean(
            self.root_states[:, 2].unsqueeze(1) - self.measured_heights, dim=1
        )
        stand_idx = base_height < 0.35
        upright_idx = (base_height >= 0.40) & (-self.projected_gravity[:, 2] > 0.7)
        stand_ready_idx = (base_height >= 0.60) & (-self.projected_gravity[:, 2] > 0.75)
        # 第三段：0.4m到目标高度
        walk_idx = upright_idx
        walk_idx_num = torch.sum(1.0 * walk_idx)
        # 第四段：达到接近完整站立的高度和姿态后再优化最终站姿
        moving_idx = stand_ready_idx & (self.force_scale < 100.0)

        # reward update
        self.reward_group = self.reward_group_list["reward_group_2"]
        if torch.sum(1.0 * stand_idx) > self.num_envs * 2 / 3:
            self.reward_group = self.reward_group_list["reward_group_2"]
        elif torch.sum(1.0 * walk_idx) > self.num_envs * 2 / 3:
            self.reward_group = self.reward_group_list["reward_group_3"]
            if torch.sum(1.0 * moving_idx) > self.num_envs * 2 / 3:
                self.reward_group = self.reward_group_list["reward_group_4"]

    def _reward_register(self):
        """reward register function"""
        reward_register(self.RewardManager)

    def _update_base_height_target(self):
        target_height_list = self.cfg.rewards.curriculum.target_height
        base_height = torch.mean(self.root_states[:, 2].unsqueeze(1) - self.measured_heights, dim=1)
        self.target_height = target_height_list[0] * torch.ones(self.num_envs, device=self.device)
        idx = (base_height >= target_height_list[0] * 0.8) & (base_height < target_height_list[1])
        self.target_height[idx] = target_height_list[1]
        idx = (base_height >= target_height_list[1] * 0.8) & (base_height < target_height_list[2])
        self.target_height[idx] = target_height_list[2]
        idx = (base_height >= target_height_list[2] * 0.8) & (base_height < target_height_list[3])
        self.target_height[idx] = target_height_list[3]
        idx = (base_height >= target_height_list[3] * 0.8)
        self.target_height[idx] = self.cfg.rewards.base_height_target

    def _pre_reward_callback(self):
        self.rigid_body_parameter_calculation()

    def rigid_body_parameter_calculation(self):
        """calaculate some robot's rigid body parameters"""
        states = self.gym.acquire_rigid_body_state_tensor(self.sim)
        body_states = gymtorch.wrap_tensor(states)
        self.body_states_reshape = body_states.reshape(self.num_envs, self.num_bodies, 13)
        left_hip_idx = self.body_indices[2]
        left_foot_idx = self.feet_indices[0]
        right_hip_idx = self.body_indices[6]
        right_foot_idx = self.feet_indices[1]
        self.feet_distance_z = torch.abs(
            self.body_states_reshape[:, left_foot_idx, 2]
            - self.body_states_reshape[:, right_foot_idx, 2]
        ).squeeze(-1)
        self.feet_distance_x = torch.abs(
            self.body_states_reshape[:, left_foot_idx, 0]
            - self.body_states_reshape[:, right_foot_idx, 0]
        ).squeeze(-1)

        self.feet_distance_y = torch.abs(
            self.body_states_reshape[:, left_foot_idx, 1]
            - self.body_states_reshape[:, right_foot_idx, 1]
        ).squeeze(-1)
        self.feet_distance_z_l2r = (
            self.body_states_reshape[:, left_foot_idx, 2]
            - self.body_states_reshape[:, right_foot_idx, 2]
        ).squeeze(-1)
        self.feet_distance_z_r2l = (
            self.body_states_reshape[:, right_foot_idx, 2]
            - self.body_states_reshape[:, left_foot_idx, 2]
        ).squeeze(-1)

        self.lfeet_vel_y = torch.abs(self.body_states_reshape[:, left_foot_idx, 8]).squeeze(-1)
        self.rfeet_vel_y = torch.abs(self.body_states_reshape[:, right_foot_idx, 8]).squeeze(-1)

        self.contacts_x = torch.abs(self.contact_forces[:, self.feet_indices, 0]) > 1.0
        self.lcontacts_x = (
            torch.abs(self.contact_forces[:, self.feet_indices[0], 0]) > 1.0
        )
        self.rcontacts_x = (
            torch.abs(self.contact_forces[:, self.feet_indices[1], 0]) > 1.0
        )
        self.contacts_z = torch.abs(self.contact_forces[:, self.feet_indices, 2]) > 1.0
        self.single_contact_x = torch.sum(1.0 * self.contacts_x, dim=1) == 1
        self.two_contact_x = torch.sum(1.0 * self.contacts_x, dim=1) == 2

        self.single_contact_z = torch.sum(1.0 * self.contacts_z, dim=1) == 1
        self.two_contact_z = torch.sum(1.0 * self.contacts_z, dim=1) == 2

        self.lfeet_fem_distance_x = (
            self.body_states_reshape[:, left_hip_idx, 0]
            - self.body_states_reshape[:, left_foot_idx, 0]
        )
        self.rfeet_fem_distance_x = (
            self.body_states_reshape[:, right_hip_idx, 0]
            - self.body_states_reshape[:, right_foot_idx, 0]
        )

    def _compute_torques(self, actions):
        """Compute torques from actions."""
        self.action_scale = self.cfg.control.action_scale
        if self.cfg.control.using_actions_scale_changing & (
            (self.common_step_counter - 1) / 24
            == self.cfg.control.action_scale_changing_start_epochs
        ):
            self._action_scale_update()

        actions_scaled = actions * torch.tensor(self.action_scale, device=self.device)
        control_type = self.cfg.control.control_type
        torques = torch.zeros_like(actions_scaled)
        joint_control_name = list(control_type.keys())

        self.target_dof_pos = actions_scaled + self.default_dof_pos
        for j in range(self.num_dofs):
            joint_control_j = (
                j if j < self.num_dofs / 2 else j - int(self.num_dofs / 2)
            )
            if control_type[joint_control_name[joint_control_j]] == "P":
                torques[:, j] = (
                    self.p_gains[:, j]
                    * (
                        actions_scaled[:, j]
                        + self.default_dof_pos[:, j]
                        - self.dof_pos[:, j]
                    )
                    - self.d_gains[:, j] * self.dof_vel[:, j]
                )
            elif control_type[joint_control_name[joint_control_j]] == "V":
                torques[:, j] = (
                    self.p_gains[:, j] * (actions_scaled[:, j] - self.dof_vel[:, j])
                    - self.d_gains[:, j]
                    * (self.dof_vel[:, j] - self.last_dof_vel[:, j])
                    / self.sim_params.dt
                )
            elif control_type[joint_control_name[joint_control_j]] == "T":
                torques = actions_scaled
            else:
                raise NameError(
                    f"Unknown controller type: {control_type[joint_control_name[joint_control_j]]}"
                )
        if self.cfg.domain_rand.randomize_motor_strength:
            self.torques[:, self.motor_rigid_idx] = (
                self.motor_strength[:, :] * self.torques[:, self.motor_rigid_idx]
            )

        return torch.clip(torques, -self.torque_limits, self.torque_limits)

    def _action_scale_update(self):
        """update the action scale value"""
        update_end_epoch = self.cfg.control.action_scale_changing_end_epochs
        update_using_epoch = (
            update_end_epoch - self.cfg.control.action_scale_changing_start_epochs
        )
        action_scale_final = self.cfg.control.action_scale_final
        time_coeff = (
            update_end_epoch - (self.common_step_counter - 1) / 24
        ) / update_using_epoch
        for i in range(len(self.action_scale)):
            self.action_scale[i] = action_scale_final[i] + (
                self.action_scale[i] - action_scale_final[i]
            ) * time_coeff

    def _reset_dofs(self, env_ids):
        """Resets DOF position and velocities of selected environments"""
        self.dof_pos[env_ids] = self.default_dof_pos * torch_rand_float(
            0.1, 1.5, (len(env_ids), self.num_dof), device=self.device
        )
        iteration = (self.common_step_counter - 1) / 24 - 1
        if iteration > 3000:
            lie_idx = env_ids > (self.num_envs // 2)
            self.dof_pos[env_ids[lie_idx]] = self.default_dof_pos

        second_leg_fraction = self._second_leg_pose_fraction(iteration)
        if self.second_leg_pose is not None and second_leg_fraction > 0.0:
            second_leg_mask = torch.rand(
                len(env_ids), device=self.device
            ) < second_leg_fraction
            self.dof_pos[env_ids[second_leg_mask]] = self.second_leg_pose

        self.dof_vel[env_ids] = 0.0

        env_ids_int32 = env_ids.to(dtype=torch.int32)
        self.gym.set_dof_state_tensor_indexed(
            self.sim,
            gymtorch.unwrap_tensor(self.dof_state),
            gymtorch.unwrap_tensor(env_ids_int32),
            len(env_ids_int32),
        )

    def _reset_root_states(self, env_ids):
        """Resets ROOT states position and velocities of selected environments"""
        if self.custom_origins:
            self.root_states[env_ids] = self.base_init_state
            self.root_states[env_ids, :3] += self.env_origins[env_ids]
            self.root_states[env_ids, :2] += torch_rand_float(
                -1.0, 1.0, (len(env_ids), 2), device=self.device
            )
        else:
            self.root_states[env_ids] = self.base_init_state
            self.root_states[env_ids, :3] += self.env_origins[env_ids]

        self.root_states[env_ids, 7:13] = torch_rand_float(
            -0.5, 0.5, (len(env_ids), 6), device=self.device
        )
        env_ids_int32 = env_ids.to(dtype=torch.int32)

        self.gym.set_actor_root_state_tensor_indexed(
            self.sim,
            gymtorch.unwrap_tensor(self.root_states),
            gymtorch.unwrap_tensor(env_ids_int32),
            len(env_ids_int32),
        )
