# SPDX-License-Identifier: Apache-2.0
#
# Copyright (c) 2024 LimX Dynamics Technology Co., Ltd.
# Copyright (c) 2026 tron1-rl-getup Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Prominent Notice of Modifications (Apache-2.0 Section 4(b)):
# This file is a derivative extension of LimX Dynamics WheelfootController for
# the TRON1 fall-recovery policy (RL_TYPE=getup_gym), adding 34-dim observation
# assembly, 5-frame history synchronization, torque-clamped hybrid leg-position
# / wheel-velocity control, and a dual-stream sensor-freshness safety watchdog.

import copy
import os
import time

import numpy as np
import yaml
from scipy.spatial.transform import Rotation as R

import limxsdk.datatypes as datatypes
import limxsdk.robot.Rate as Rate

from .WheelfootController import WheelfootController


class GetupWheelfootController(WheelfootController):
    """Deployment adapter for the custom getup_gym WF_TRON1A policy."""

    def __init__(self, model_dir, robot, robot_type, rl_type, start_controller, clock=None):
        self._clock = clock if clock is not None else time.monotonic
        self.simulation_mode = bool(start_controller)
        self.robot_state_sequence = 0
        self.imu_data_sequence = 0
        self.robot_state_received = False
        self.imu_data_received = False
        self.last_robot_state_time = None
        self.last_imu_data_time = None
        self.sensor_fault_latched = False
        self.sensor_fault_reason = None
        super().__init__(model_dir, robot, robot_type, rl_type, start_controller)
        self._validate_models()
        self._reset_policy_state()

    def load_config(self, config_file):
        getup_config_file = os.path.join(os.path.dirname(config_file), "getup_params.yaml")
        super().load_config(getup_config_file)

        with open(getup_config_file, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)["PointfootCfg"]

        deployment_cfg = cfg["deployment"]
        self.action_scales = np.asarray(cfg["control"]["action_scales"], dtype=np.float32)
        self.command_scales = np.asarray(cfg["normalization"]["command_scales"], dtype=np.float32)
        self.warmup_policy_steps = int(deployment_cfg["warmup_policy_steps"])
        self.sim_policy_state_decimation = int(
            deployment_cfg.get("sim_policy_state_decimation", 20)
        )
        self.duplicate_history_samples = bool(deployment_cfg["duplicate_history_samples"])
        self.accept_velocity_commands = bool(deployment_cfg["accept_velocity_commands"])
        self.diagnostics_interval = max(
            1, int(self.loop_frequency / float(deployment_cfg["diagnostics_hz"]))
        )
        self.sensor_timeout_sec = float(deployment_cfg.get("sensor_timeout_sec", 0.25))
        self.require_restart_after_sensor_timeout = bool(
            deployment_cfg.get("require_restart_after_sensor_timeout", True)
        )
        self.leg_torque_limit = float(self.control_cfg["user_torque_limit"])

        if self.joint_num != 8 or self.action_scales.shape != (8,):
            raise ValueError("getup_gym WF_TRON1A deployment requires exactly 8 joints/actions")
        if self.sim_policy_state_decimation < 1:
            raise ValueError("sim_policy_state_decimation must be at least 1")
        if self.sensor_timeout_sec <= 0.0:
            raise ValueError("sensor_timeout_sec must be strictly positive")

    @staticmethod
    def _concrete_shape(shape):
        return tuple(int(value) if isinstance(value, int) else value for value in shape)

    def _validate_models(self):
        expected = {
            "policy input": (1, 46),
            "policy output": (1, 8),
            "encoder input": (1, 170),
            "encoder output": (1, 12),
        }
        actual = {
            "policy input": self._concrete_shape(self.policy_input_shapes[0]),
            "policy output": self._concrete_shape(self.policy_output_shapes[0]),
            "encoder input": self._concrete_shape(self.encoder_input_shapes[0]),
            "encoder output": self._concrete_shape(self.encoder_output_shapes[0]),
        }
        for name, expected_shape in expected.items():
            if actual[name] != expected_shape:
                raise ValueError(f"Unexpected {name} shape: {actual[name]}, expected {expected_shape}")

    def _reset_policy_state(self):
        self.actions = np.zeros(self.actions_size, dtype=np.float32)
        self.last_actions = np.zeros(self.actions_size, dtype=np.float32)
        self.observations = np.zeros(self.observations_size, dtype=np.float32)
        self.proprio_history_buffer = np.zeros(self.encoder_input_size, dtype=np.float32)
        self.encoder_out = np.zeros(self.encoder_output_size, dtype=np.float32)
        self.loop_count = 0
        self.policy_step_count = 0
        self.last_policy_state_sequence = (
            self.robot_state_sequence - self.sim_policy_state_decimation
        )

    def reset_fault_and_policy_state(self):
        """Explicitly clear latched sensor fault and restart policy from warm-up step 0."""
        self.sensor_fault_latched = False
        self.sensor_fault_reason = None
        self._reset_policy_state()

    def _check_sensor_freshness(self, now=None):
        """Verify both robot_state and imu_data streams are fresh within sensor_timeout_sec."""
        current_time = self._clock() if now is None else float(now)
        stale_sources = []

        if self.last_robot_state_time is None:
            stale_sources.append("robot_state(uninitialized)")
        else:
            state_age = current_time - self.last_robot_state_time
            if state_age > self.sensor_timeout_sec:
                stale_sources.append(
                    f"robot_state(age={state_age:.3f}s>timeout={self.sensor_timeout_sec:.3f}s)"
                )

        if self.last_imu_data_time is None:
            stale_sources.append("imu_data(uninitialized)")
        else:
            imu_age = current_time - self.last_imu_data_time
            if imu_age > self.sensor_timeout_sec:
                stale_sources.append(
                    f"imu_data(age={imu_age:.3f}s>timeout={self.sensor_timeout_sec:.3f}s)"
                )

        if stale_sources:
            reason = ", ".join(stale_sources)
            if not self.sensor_fault_latched:
                print(
                    f"[getup_gym][SAFETY] Sensor freshness fault ({reason}); "
                    "latching zero-stiffness passive damping safe mode."
                )
            self.sensor_fault_latched = True
            self.sensor_fault_reason = reason
            return False

        if self.sensor_fault_latched:
            if self.require_restart_after_sensor_timeout:
                return False
            self.reset_fault_and_policy_state()

        return True

    def _apply_safe_passive_damping(self):
        """Command zero stiffness and zero torque with pure passive damping on all joints."""
        leg_kd = float(self.control_cfg["damping"])
        wheel_kd = float(self.wheel_joint_damping)
        for index in range(self.joint_num):
            kd = wheel_kd if index in (3, 7) else leg_kd
            self.set_joint_command(index, 0.0, 0.0, 0.0, 0.0, kd)

    def _policy_update_due(self):
        if not self.simulation_mode:
            return self.loop_count % self.control_cfg["decimation"] == 0

        state_sequence = self.robot_state_sequence
        if state_sequence - self.last_policy_state_sequence < self.sim_policy_state_decimation:
            return False
        self.last_policy_state_sequence = state_sequence
        return True

    def _append_history(self, observation):
        self.proprio_history_buffer[:-self.observations_size] = (
            self.proprio_history_buffer[self.observations_size:]
        )
        self.proprio_history_buffer[-self.observations_size:] = observation

    def compute_observation(self):
        robot_state = copy.deepcopy(self.robot_state)
        imu_data = copy.deepcopy(self.imu_data)

        joint_positions = np.asarray(robot_state.q, dtype=np.float32)
        joint_velocities = np.asarray(robot_state.dq, dtype=np.float32)
        if joint_positions.shape != (self.joint_num,) or joint_velocities.shape != (self.joint_num,):
            raise ValueError("Robot state does not contain 8 joint positions and velocities")

        quaternion = np.asarray(imu_data.quat, dtype=np.float64)
        quaternion_norm = np.linalg.norm(quaternion)
        if quaternion.shape != (4,) or not np.isfinite(quaternion_norm) or quaternion_norm < 1e-6:
            raise ValueError(f"Invalid IMU quaternion: {quaternion}")
        quaternion /= quaternion_norm

        inverse_rotation = R.from_quat(quaternion).inv()
        projected_gravity = inverse_rotation.apply(np.array([0.0, 0.0, -1.0]))
        base_ang_vel = np.asarray(imu_data.gyro, dtype=np.float64)

        imu_offset = R.from_euler("zyx", self.imu_orientation_offset)
        projected_gravity = imu_offset.apply(projected_gravity)
        base_ang_vel = imu_offset.apply(base_ang_vel)

        commands = self.commands if self.accept_velocity_commands else np.zeros(3)
        scaled_commands = np.asarray(commands, dtype=np.float32) * self.command_scales

        left_leg_position = joint_positions[0:3] - self.init_joint_angles[0:3]
        right_leg_position = joint_positions[4:7] - self.init_joint_angles[4:7]
        observation = np.concatenate(
            [
                np.zeros(3),
                base_ang_vel * self.obs_scales["ang_vel"],
                projected_gravity,
                scaled_commands,
                left_leg_position * self.obs_scales["dof_pos"],
                right_leg_position * self.obs_scales["dof_pos"],
                joint_velocities * self.obs_scales["dof_vel"],
                self.last_actions,
            ]
        ).astype(np.float32)

        if observation.shape != (self.observations_size,) or not np.all(np.isfinite(observation)):
            raise ValueError(f"Invalid policy observation: shape={observation.shape}")
        clip = float(self.rl_cfg["clip_scales"]["clip_observations"])
        return np.clip(observation, -clip, clip)

    def _infer_action(self, observation):
        self._append_history(observation)
        encoder_input = self.proprio_history_buffer[np.newaxis, :].astype(np.float32)
        encoder_output = self.encoder_session.run(
            self.encoder_output_names,
            {self.encoder_input_names[0]: encoder_input},
        )[0]
        self.encoder_out = np.asarray(encoder_output, dtype=np.float32).reshape(-1)

        actor_input = np.concatenate([self.encoder_out, observation])[np.newaxis, :]
        policy_output = self.policy_session.run(
            self.policy_output_names,
            {self.policy_input_names[0]: actor_input.astype(np.float32)},
        )[0]
        proposed_action = np.asarray(policy_output, dtype=np.float32).reshape(-1)
        if proposed_action.shape != (self.actions_size,) or not np.all(np.isfinite(proposed_action)):
            raise ValueError(f"Policy produced invalid actions: {proposed_action}")

        action_clip = float(self.rl_cfg["clip_scales"]["clip_actions"])
        proposed_action = np.clip(proposed_action, -action_clip, action_clip)
        if self.policy_step_count < self.warmup_policy_steps:
            applied_action = np.zeros_like(proposed_action)
        else:
            applied_action = proposed_action

        # Training appends the current observation a second time after each step,
        # producing the 5-slot history pattern [o_{t-2}, o_{t-2}, o_{t-1}, o_{t-1}, o_t].
        if self.duplicate_history_samples:
            self._append_history(observation)

        self.policy_step_count += 1
        self.observations = observation
        self.actions = applied_action
        self.last_actions = applied_action.copy()

    def _apply_joint_commands(self):
        joint_positions = np.asarray(self.robot_state.q, dtype=np.float64)
        joint_velocities = np.asarray(self.robot_state.dq, dtype=np.float64)
        kp = float(self.control_cfg["stiffness"])
        kd = float(self.control_cfg["damping"])
        wheel_kd = float(self.wheel_joint_damping)

        for index in range(self.joint_num):
            if index not in (3, 7):
                raw_target = self.init_joint_angles[index] + self.action_scales[index] * self.actions[index]
                target_min = joint_positions[index] + (
                    -self.leg_torque_limit + kd * joint_velocities[index]
                ) / kp
                target_max = joint_positions[index] + (
                    self.leg_torque_limit + kd * joint_velocities[index]
                ) / kp
                target = float(np.clip(raw_target, target_min, target_max))
                self.set_joint_command(index, target, 0.0, 0.0, kp, kd)
            else:
                raw_velocity = self.action_scales[index] * self.actions[index]
                velocity_delta = self.wheel_joint_torque_limit / wheel_kd
                target_velocity = float(
                    np.clip(
                        raw_velocity,
                        joint_velocities[index] - velocity_delta,
                        joint_velocities[index] + velocity_delta,
                    )
                )
                self.set_joint_command(index, 0.0, target_velocity, 0.0, 0.0, wheel_kd)

    def _print_diagnostics(self):
        joint_positions = np.asarray(self.robot_state.q, dtype=np.float64)
        joint_velocities = np.asarray(self.robot_state.dq, dtype=np.float64)
        commanded_positions = np.asarray(self.robot_cmd.q, dtype=np.float64)
        commanded_velocities = np.asarray(self.robot_cmd.dq, dtype=np.float64)
        estimated_torque = np.zeros(self.joint_num)
        leg_indices = [0, 1, 2, 4, 5, 6]
        estimated_torque[leg_indices] = (
            self.control_cfg["stiffness"]
            * (commanded_positions[leg_indices] - joint_positions[leg_indices])
            - self.control_cfg["damping"] * joint_velocities[leg_indices]
        )
        estimated_torque[[3, 7]] = self.wheel_joint_damping * (
            commanded_velocities[[3, 7]] - joint_velocities[[3, 7]]
        )
        print(
            "[getup_gym] "
            f"policy_step={self.policy_step_count} "
            f"wheel_action={self.actions[[3, 7]].round(3).tolist()} "
            f"wheel_dq={joint_velocities[[3, 7]].round(3).tolist()} "
            f"max_est_tau={np.max(np.abs(estimated_torque)):.2f}Nm"
        )

    def step_control_loop(self, now=None):
        """Execute one low-level control tick with dual-stream sensor freshness gating."""
        if not self._check_sensor_freshness(now=now):
            self._apply_safe_passive_damping()
            self.robot.publishRobotCmd(self.robot_cmd)
            if self.loop_count % self.diagnostics_interval == 0:
                print(
                    "[getup_gym][SAFETY] Passive damping latched "
                    f"(reason={self.sensor_fault_reason})"
                )
            self.loop_count += 1
            return False

        if self._policy_update_due():
            self._infer_action(self.compute_observation())
        self._apply_joint_commands()
        self.robot.publishRobotCmd(self.robot_cmd)
        if self.loop_count % self.diagnostics_interval == 0:
            self._print_diagnostics()
        self.loop_count += 1
        return True

    def run(self):
        while not self.start_controller:
            time.sleep(1.0)

        print("Waiting for robot state and IMU data...")
        while self.start_controller and not (self.robot_state_received and self.imu_data_received):
            time.sleep(0.01)
        if not self.start_controller:
            return

        print(
            "Starting getup_gym controller: 200 Hz low-level, nominal 50 Hz policy, "
            f"{self.warmup_policy_steps} warm-up policy steps, "
            f"sensor_timeout={self.sensor_timeout_sec:.2f}s"
        )
        if self.simulation_mode:
            print(
                "[getup_gym] MuJoCo-time policy sync: "
                f"1 update per {self.sim_policy_state_decimation} simulator states"
            )
        self.reset_fault_and_policy_state()
        rate = Rate(self.loop_frequency)
        try:
            while self.start_controller:
                self.step_control_loop()
                rate.sleep()
        finally:
            self._apply_safe_passive_damping()
            self.robot.publishRobotCmd(self.robot_cmd)
            time.sleep(1.0)

    def robot_state_callback(self, robot_state: datatypes.RobotState):
        super().robot_state_callback(robot_state)
        self.robot_state_sequence += 1
        self.robot_state_received = True
        self.last_robot_state_time = self._clock()

    def imu_data_callback(self, imu_data: datatypes.ImuData):
        super().imu_data_callback(imu_data)
        self.imu_data_sequence += 1
        self.imu_data_received = True
        self.last_imu_data_time = self._clock()

    def sensor_joy_callback(self, sensor_joy: datatypes.SensorJoy):
        super().sensor_joy_callback(sensor_joy)
        if not self.accept_velocity_commands:
            self.commands[:] = 0.0
