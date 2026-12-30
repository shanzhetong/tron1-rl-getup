# Code Implementation Guide

This guide traces the complete code execution path and data flow across all four runtime stages of **tron1-rl-getup**: **Training (`training/`)** $\rightarrow$ **Export (`export/`)** $\rightarrow$ **Simulation (`simulation/`)** $\rightarrow$ **Deployment (`deployment/`)**.

---

## 1. End-to-End Pipeline Overview

```mermaid
flowchart TD
    A["training/scripts/train.py"] --> B["training/getup_gym/utils/registry.py<br/>task_registry['Tron1WheelFoot']"]
    B --> C["training/getup_gym/envs/tron1_wheelfoot/{config.py,env.py}<br/>1024 Isaac Gym Envs"]
    C --> D["training/getup_gym/runners/on_policy_runner.py<br/>CTS Rollout + TSPPO + EncoderMSE"]
    D --> E["models/checkpoints/<br/>policy.pt, student_encoder.pt, teacher_encoder.pt"]
    E --> F["export/export_onnx.py<br/>Standalone Export + ONNX Parity Check"]
    F --> G["models/onnx/ &<br/>deployment/controllers/model/WF_TRON1A/policy/getup_gym/"]
    G --> H["deployment/main.py<br/>GetupWheelfootController (200Hz / 50Hz)"]
    I["simulation/simulator.py<br/>MuJoCo (1000Hz) + GETUP_MODEL_VARIANT=getup_gym"] <-->|"LimX SDK<br/>RobotState / ImuData / RobotCmd"| H
```

### Nested Timing Loops

Understanding the codebase starts with distinguishing four nested loops:

1. **Training Iteration Loop** (`OnPolicyRunner.learn`, up to `7500` iterations): Collects `24` policy steps across `1024` environments, runs `5` PPO epochs and `5` Student Encoder MSE epochs, advances curricula, and saves checkpoints every `50` iterations.
2. **Policy Step Loop** (nominal `50 Hz`, `20 ms`): Computes 34-dim observations, runs `StudentEncoder`/`TeacherEncoder` (`-> 12-dim latent`), runs `Actor` (`46 -> 8`), and clips actions.
3. **Physics Sub-step Loop**:
   - In Isaac Gym (`LeggedRobot.step`): runs `decimation = 4` sub-steps at `dt = 5 ms` (`200 Hz`), recomputing PD/velocity torques each sub-step.
   - In MuJoCo (`SimulatorMujoco.run`): steps physics at `1 ms` (`1000 Hz`) and publishes `RobotState`/`ImuData` each step; `GetupWheelfootController` executes its low-level command loop at `200 Hz` and triggers policy inference whenever at least `20` simulator state callbacks have arrived (`>= 20 ms`, nominal `50 Hz`).
4. **Episode Lifecycle**: Resets environments on timeout (`20 s` = `1000` policy steps in training), re-randomizes PD gains and reset leg poses, and zeroes actions for `31` warm-up steps (`real_episode_length_buf > 30`, indices `0..30`, mirrored by `warmup_policy_steps = 31` in deployment).

---

## 2. Training Module Walkthrough (`training/`)

### 2.1 Entrypoint and Task Registration

| File | Responsibility |
| --- | --- |
| `training/scripts/train.py` | Sets single-thread BLAS/OMP env vars, imports `isaacgym` before `torch`, builds env and runner via `task_registry`, and runs `runner.learn(...)`. |
| `training/scripts/train_safe.sh` | Runs `nvidia-smi` and CUDA pre-flight checks before invoking `scripts/train.py` with `TASK=Tron1WheelFoot` by default. |
| `training/scripts/play.py` | Overrides `num_envs_teacher = 0` to evaluate pure Student inference, supports `--checkpoint-dir` for cold-clone evaluation from `models/checkpoints/` (without `logs/`) as well as `--load_run`/`--checkpoint`, and prints `TorqueStats` and `GetupSuccessStats`. |
| `training/getup_gym/common/checkpoint_loader.py` | Standalone directory loader (`load_checkpoints_from_dir`) loading `policy.pt`, `student_encoder.pt`, and optional `teacher_encoder.pt` cleanly. |
| `training/getup_gym/utils/registry.py` | Registers the default task `"Tron1WheelFoot"` mapping to `(Tron1WheelFoot, Tron1WheelFootCfg(), Tron1WheelFootPPO())`. |
| `training/getup_gym/common/task_registry.py` | Instantiates Isaac Gym (`make_env`) and `OnPolicyRunner` (`make_alg_runner`), resolving log paths under `GETUP_GYM_ROOT_DIR/logs/<task>`. |
| `training/getup_gym/common/helpers.py` | CLI parser (`get_args()`, default `--task=Tron1WheelFoot`), config overrides, and checkpoint resolution helpers. |

### 2.2 Environment Implementation (`tron1_wheelfoot/`)

`Tron1WheelFoot` (`training/getup_gym/envs/tron1_wheelfoot/env.py`) inherits from `LeggedRobot` (`training/getup_gym/envs/legged_robot.py`) and overrides the key robot-specific methods:

- **Asset Loading**: `Tron1WheelFootCfg.asset.file` resolves `"{GETUP_GYM_ROOT_DIR}/getup_gym/robots/WF_TRON1A/urdf/robot.urdf"` via `GETUP_GYM_ROOT_DIR` (`training/`).
- **Reset & Curriculum**:
  - `_reset_root_states(env_ids)`: initializes `base_Link` at `[0, 0, 0.1]` with `xyzw` quaternion `[0, -0.7071068, 0, 0.7071068]` and random linear/angular velocity perturbations in `[-0.5, 0.5]`.
  - `_reset_dofs(env_ids)`: scales default joint angles by `Uniform(0.1, 1.5)`, assigns exact default pose to half of the envs after iteration `3000`, and mixes in `second_leg_pose` via `linear_curriculum_fraction` (`training/getup_gym/reset_curriculum.py`, `5% -> 25%` across iterations `2000..4000`).
  - `_reset_pd_params(env_ids)`: samples per-env leg `Kp`, `Kd` and wheel `Kv` within `±10%` ranges on reset.
- **Observation Builders**:
  - `compute_observations_without_noise()` $\rightarrow$ builds the 34-dim `obs_buf` (note `self.base_lin_vel * ... * 0` zeros indices `0:3`, and only leg indices `0:3` and `4:7` enter joint position deltas).
  - `compute_observations()` $\rightarrow$ invokes `compute_privileged_observations()` (222-dim), `compute_teacher_encoder_observations()` (20-dim), adds sensor noise, appends to the 5-frame ring buffer via `last_observations_save()`, and flattens to `student_encoder_obs_buf` (170-dim).
- **Hybrid Actuation**:
  - `_compute_torques(actions)` iterates over the 8 DOFs: `"P"` joints (`abad`, `hip`, `knee`) compute position PD torques against `actions_scaled + default_dof_pos`, while `"V"` joints (`wheel`) compute velocity-tracking torques against `actions_scaled`, finally clipping to `±self.torque_limits`.
- **Pull-Up Assistance**:
  - `LeggedRobot._base_force_pull_up()` computes height-proportional vertical assistance decaying linearly to `0` at `pull_up_end_epochs = 3000`, applied only during training when `using_pull_up = True`.
- **Stage-Wise Rewards**:
  - `_reward_update()` and `_update_base_height_target()` step through `reward_group_1..4` and target heights `[0.30, 0.45, 0.60, 0.75] m`, evaluating functions registered in `training/getup_gym/common/reward_functions.py` via `RewardManager`.

### 2.3 CTS Runner, PPO, and Neural Modules

| File | Key Classes & Data Flow |
| --- | --- |
| `training/getup_gym/modules/actor_critic.py` | `ActorCritic`: `actor` (`46 -> 512 -> 256 -> 128 -> 8`, ELU), `critic` (`234 -> 512 -> 256 -> 128 -> 1`, ELU), learnable action `std` parameter. |
| `training/getup_gym/modules/encoder.py` | `TeacherEncoder` (`20 -> 256 -> 128 -> 12`, ELU) and `StudentEncoder` (`170 -> 256 -> 128 -> 12`, ELU), returning `{"zt": tensor}`. |
| `training/getup_gym/runners/on_policy_runner.py` | `OnPolicyRunner`: initializes both encoders under `algorithms == "CTS"`, concatenates `st[:768]` and `zt[768:]` with `obs` (`46-dim`), collects `24`-step rollouts, invokes `TSPPO.update()` and `EncoderMSE.update()`, and saves `model_<iter>.pt` plus encoder checkpoints. |
| `training/getup_gym/algorithms/ts_ppo.py` | `TSPPO`: GAE return calculation (`RolloutStorage`), clipped PPO surrogate loss, clipped value loss, entropy bonus, adaptive KL learning-rate schedule, joint optimization of `ActorCritic` + `TeacherEncoder`. |
| `training/getup_gym/algorithms/encoder_mse.py` | `EncoderMSE`: supervised MSE distillation from detached Teacher latent `st` to Student latent `zt` over mini-batches stored in `EncoderStorage`. |

---

## 3. Standalone Export Module (`export/`)

`export/export_onnx.py` decouples ONNX generation from Isaac Gym:

1. Inserts `../training` into `sys.path` to import only pure-PyTorch `ActorCritic` and `StudentEncoder`.
2. Loads `models/checkpoints/policy.pt` and `models/checkpoints/student_encoder.pt` (overridable via `--policy` and `--student-encoder`) and infers all layer widths directly from `state_dict` tensor shapes.
3. Wraps `StudentEncoder` with `StudentEncoderTensor` so `forward()` returns the `zt` tensor directly instead of a Python `dict`.
4. Exports `policy.onnx` (`observation [1, 46] -> action [1, 8]`) and `encoder.onnx` (`student_encoder_input [1, 170] -> zt [1, 12]`) using ONNX opset 11 into a temporary staging directory first.
5. Enforces PyTorch vs. `onnxruntime` verification on both zero and random inputs against `--atol` (default `1e-5`), supporting cross-environment verification via `--verify-python`. Verification is mandatory under `--sync-deploy` (refusing `--skip-verify` and failing closed without touching existing targets if `onnxruntime` is missing or errors exceed `--atol`).
6. After verification passes, atomically installs (`os.replace`) both ONNX files into `--output-dir` (default `models/onnx/`) and, when `--sync-deploy` is specified, into `deployment/controllers/model/WF_TRON1A/policy/getup_gym/`.

---

## 4. MuJoCo Simulation Module (`simulation/`)

`simulation/simulator.py` wraps `mujoco` and `limxsdk`:

1. **Model Loading**: Resolves `simulation/robot-description/pointfoot/${ROBOT_TYPE}/xml/robot.xml`.
2. **`apply_model_variant()`**: When `GETUP_MODEL_VARIANT=getup_gym`, sets `dof_armature[6:] = 0.001` and applies in-memory collision geom overrides (`abad_{L,R}`, `hip_{L,R}`, `wheel_{L,R}`) to match `training/getup_gym/robots/WF_TRON1A/urdf/robot.urdf`.
3. **`apply_initial_pose()`**:
   - `default`: keeps standard upright XML configuration.
   - `side`: resets `mujoco_data.qpos` to `[0, 0, 0.1, 0.7071068, 0, -0.7071068, 0, 0, -0.35, 0.75, 0, 0, 0.35, -0.75, 0]` (`wxyz` quaternion) and calls `mj_forward` without modifying `model.qpos0`.
4. **Simulation Loop (`run()`)**: Steps MuJoCo (`mj_step`), reads joint states `qpos[7:]` / `qvel[6:]`, computes actuator torques `Kp*(q_des - q) + Kd*(dq_des - dq) + tau`, and publishes `RobotState` and IMU (`quat`, `gyro`, `acc`) over LimX SDK.

---

## 5. Deployment Module (`deployment/`)

### 5.1 Launcher (`deployment/main.py`)

Reads `ROBOT_TYPE` and `RL_TYPE` (`isaacgym`, `isaaclab`, or `getup_gym`), connects to `robot_ip` (default `127.0.0.1`), and dispatches `WF_*` + `RL_TYPE=getup_gym` to `GetupWheelfootController`.

### 5.2 Controller Execution Flow (`GetupWheelfootController.py`)

1. **Configuration & Model Validation (`__init__`, `load_config`, `_validate_models`)**:
   - Loads `deployment/controllers/model/WF_TRON1A/getup_params.yaml`.
   - Asserts exact ONNX shapes: encoder `[1, 170] -> [1, 12]`, policy `[1, 46] -> [1, 8]`.
2. **Dual-Stream Sensor Freshness Watchdog (`_check_sensor_freshness`, `step_control_loop`)**:
   - Both `robot_state_callback` and `imu_data_callback` record monotonic arrival timestamps (`time.monotonic()`).
   - Every 200 Hz tick checks that both streams are fresher than `sensor_timeout_sec` (`0.25 s`). On timeout of either stream, `sensor_fault_latched` is set, policy inference stops, and `_apply_safe_passive_damping()` publishes zero-stiffness passive damping (`q=0, dq=0, tau=0, Kp=0, Kd_leg=2.5, Kd_wheel=0.8`). With `require_restart_after_sensor_timeout: true`, passive damping remains latched until restart or explicit `reset_fault_and_policy_state()`.
3. **Policy Update Gate (`_policy_update_due`)**:
   - In simulation mode (`127.0.0.1`), increments `robot_state_sequence` on each `RobotState` callback and returns `True` whenever at least `sim_policy_state_decimation = 20` states have arrived (nominal `50 Hz` in simulated time).
   - On hardware, triggers every `decimation = 4` low-level loop ticks (`200 Hz / 4 = 50 Hz` nominal).
4. **Observation Assembly (`compute_observation`)**:
   - Normalizes the IMU quaternion, computes body-frame `projected_gravity` via `R.from_quat(quaternion).inv().apply([0, 0, -1])`, applies optional `imu_orientation_offset`, concatenates the 34-dim vector matching `Tron1WheelFoot.compute_observations_without_noise()`, and clips to `[-100, 100]`.
5. **History & Inference (`_infer_action`)**:
   - Appends $o_t$ to `proprio_history_buffer` (`170-dim`, yielding `[o_{t-2}, o_{t-2}, o_{t-1}, o_{t-1}, o_t]` under `duplicate_history_samples: true`), runs `encoder.onnx` (`-> zt`), concatenates `[zt, obs]` (`46-dim`), runs `policy.onnx` (`-> proposed_action`), clips to `[-50, 50]`, enforces zero output during `policy_step_count < warmup_policy_steps (31)` (indices `0..30`, active at `31`), and performs the second history append to match training.
6. **Hybrid Command Clamping (`_apply_joint_commands`)**:
   - Leg joints (`0, 1, 2, 4, 5, 6`): position PD (`Kp=42.0, Kd=2.5`) with position target clamped to the `±80 N·m` torque envelope.
   - Wheel joints (`3, 7`): velocity mode (`Kp=0.0, Kd=0.8`) with velocity target clamped to the `±40 N·m` torque envelope.

---

## 6. Developer Extension Recipes

- **Tune Reward Weights or Curriculum**: Edit `Tron1WheelFootCfg.rewards` in `training/getup_gym/envs/tron1_wheelfoot/config.py`, run `train.py`, evaluate with `play.py`, and export with `python export/export_onnx.py --policy ... --student-encoder ... --sync-deploy`.
- **Change PD Gains or Action Scales**: Update `Tron1WheelFootCfg.control` for training and mirror identical values in `deployment/controllers/model/WF_TRON1A/getup_params.yaml` (`control.stiffness`, `damping`, `wheel_joint_damping`, `action_scales`).
- **Add New MuJoCo Test Poses**: Add a new `init_mode` branch inside `SimulatorMujoco.apply_initial_pose()` in `simulation/simulator.py` with a 15-element `[x, y, z, qw, qx, qy, qz, q0..q7]` initial vector.
- **Swap Deployed Policy Only**: Place custom `policy.onnx` and `encoder.onnx` matching the `[1, 46] -> [1, 8]` and `[1, 170] -> [1, 12]` contract in `deployment/controllers/model/WF_TRON1A/policy/getup_gym/` (or export via `export/export_onnx.py --sync-deploy`) and launch Sim2Sim.
