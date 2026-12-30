# Deployment Module (`deployment/`)

Real-time ONNX policy inference, dual-stream sensor-freshness safety watchdog, and hybrid leg-position / wheel-velocity deployment controller for the **WF_TRON1A** wheel-foot robot, adapted from LimX Dynamics [`rl-deploy-with-python`](https://github.com/limxdynamics/rl-deploy-with-python) (upstream commit `08b1f11`).

## Directory Layout

```text
deployment/
├── README.md
├── LICENSE                                  # Upstream Apache-2.0 license
├── main.py                                  # Unified launcher (ROBOT_TYPE + RL_TYPE)
├── controllers/
│   ├── __init__.py
│   ├── GetupWheelfootController.py          # TRON1 fall-recovery controller (RL_TYPE=getup_gym)
│   ├── WheelfootController.py               # Base wheel-foot locomotion controller
│   ├── PointfootController.py               # Upstream point-foot controller
│   ├── SolefootController.py                # Upstream sole-foot controller
│   └── model/WF_TRON1A/
│       ├── getup_params.yaml                # Control, normalization, watchdog & sync parameters
│       ├── params.yaml                      # Official wheel-foot locomotion parameters
│       └── policy/getup_gym/
│           ├── policy.onnx                  # Deployed Actor network ([1, 46] -> [1, 8])
│           └── encoder.onnx                 # Deployed Student encoder ([1, 170] -> [1, 12])
├── tests/
│   └── test_controller_safety.py            # Watchdog timeout, latch & warm-up boundary tests
└── limxsdk-lowlevel/                        # Submodule: LimX low-level SDK
```

> **Note on upstream reference ONNX files**: The six `.onnx` files located at `controllers/model/WF_TRON1A/policy/{policy,encoder}.onnx`, `policy/isaacgym/{policy,encoder}.onnx`, and `policy/isaaclab/{policy,encoder}.onnx` are verbatim upstream locomotion reference weights retained from LimX Dynamics `rl-deploy-with-python` (commit `08b1f11`, Apache-2.0) solely for backward compatibility with `WheelfootController`. Their binary protobufs contain upstream PyTorch export trace strings unchanged from upstream. This project's fall-recovery controller (`GetupWheelfootController`, `RL_TYPE=getup_gym`) loads exclusively `controllers/model/WF_TRON1A/policy/getup_gym/{policy,encoder}.onnx` (byte-identical to `models/onnx/{policy,encoder}.onnx`).

## Setup

Install Python runtime dependencies and the LimX low-level SDK (`limxsdk >= 3.4.0`). On Linux x86_64, `simulation/limxsdk-lowlevel/python3/amd64/` bundles `limxsdk-3.4.2-py3-none-any.whl` and `deployment/limxsdk-lowlevel/python3/amd64/` bundles `limxsdk-3.4.0-py3-none-any.whl` (both are compatible with `limxsdk >= 3.4.0` runtime environments):

```bash
pip install numpy scipy pyyaml onnxruntime
pip install simulation/limxsdk-lowlevel/python3/amd64/limxsdk-3.4.2-py3-none-any.whl
# Or: pip install deployment/limxsdk-lowlevel/python3/amd64/limxsdk-3.4.0-py3-none-any.whl
```

## Running the Controller & Safety Tests

### Sim2Sim Mode (Local MuJoCo Simulator at `127.0.0.1`)

Start `simulation/simulator.py` first, then launch from `deployment/`:

```bash
ROBOT_TYPE=WF_TRON1A RL_TYPE=getup_gym python main.py
```

### Physical Hardware Interface

Pass the robot's IP address as the first CLI argument:

```bash
ROBOT_TYPE=WF_TRON1A RL_TYPE=getup_gym python main.py <robot_ip>
```

### Unit Tests

```bash
python -m unittest discover -s deployment/tests -v
# Or with pytest:
pytest deployment/tests
```

> **Hardware safety checklist**: Before running on physical hardware, confirm the emergency stop is within reach, verify `controllers/model/WF_TRON1A/getup_params.yaml` torque limits (`user_torque_limit: 80.0`, `wheel_joint_torque_limit: 40.0`) and `sensor_timeout_sec: 0.25`, check IMU orientation offsets, and validate any newly trained policy in MuJoCo Sim2Sim first. When `robot_ip != 127.0.0.1`, `main.py` initializes `start_controller = False` so actuation waits for the SDK enable trigger.

## Controller Architecture (`GetupWheelfootController`)

### 1. Control Frequencies & Simulation-Time Synchronization

- **Low-level command loop**: `200 Hz` (`loop_frequency: 200`), publishing `RobotCmd` every `5 ms`.
- **Nominal policy inference rate**: `50 Hz` (`20 ms` nominal):
  - On hardware, triggers every `decimation: 4` ticks of the `200 Hz` loop.
  - In MuJoCo simulation (`1000 Hz` / `1 ms` physics step), triggers whenever at least `sim_policy_state_decimation: 20` simulator state callbacks have arrived since the previous policy step (`>= 20 × 1 ms = 20 ms`), keeping policy cadence locked to simulated time even if viewer rendering slows wall-clock speed.
- **Exact 31-step warm-up alignment (`warmup_policy_steps: 31`)**: Matches training's `real_episode_length_buf > 30` (starting from 0), which outputs zero actions for **31 policy steps** (`policy_step_count` `0..30`) and activates policy actions starting at step index `31`.

### 2. Dual-Stream Sensor Freshness Watchdog & Latched Safe Mode

Both `robot_state_callback` and `imu_data_callback` record monotonic arrival timestamps (`time.monotonic()`) and frame sequences. Before every control command is issued, `step_control_loop()` checks both streams against `sensor_timeout_sec` (default `0.25 s`):

- **Fault detection**: If either `robot_state` or `imu_data` stalls for longer than `sensor_timeout_sec`, `sensor_fault_latched` is immediately set to `True` and policy inference halts.
- **Zero-stiffness passive damping**: While faulted, `_apply_safe_passive_damping()` overrides all 8 joints with `q = 0.0`, `dq = 0.0`, `tau = 0.0`, `Kp = 0.0`, and pure passive damping (`Kd = 2.5` on leg joints, `Kd = 0.8` on wheels), preventing stale position/torque commands from being held.
- **Latched restart requirement**: With `require_restart_after_sensor_timeout: true` (default), the controller remains in zero-stiffness passive damping even if sensor packets resume, preventing sudden high-gain position jumps on reconnection. Recovery requires restarting the controller or explicitly calling `reset_fault_and_policy_state()`, which restarts cleanly from warm-up step `0`.

### 3. Proprioceptive History Buffer Structure

- `compute_observation()` constructs the 34-dimensional proprioceptive vector (`[zeros(3), ang_vel*0.25, projected_gravity, scaled_cmds, left_leg_delta, right_leg_delta, dof_vel*0.05, last_actions]`) clipped to `[-100, 100]`.
- `proprio_history_buffer` holds `obs_history_length = 5` slots (`5 × 34 = 170` floats, oldest to newest).
- Under `duplicate_history_samples: true`, `_infer_action()` appends the current observation $o_t$ before encoding and appends $o_t$ a second time after inference to reproduce the training environment's double-append cadence. Consequently, the 5 history slots passed into `encoder.onnx` at policy step $t$ store the exact sequence **`[o_{t-2}, o_{t-2}, o_{t-1}, o_{t-1}, o_t]`**.

### 4. Hybrid Leg-Position PD & Wheel-Velocity Control

`_apply_joint_commands()` applies distinct control laws for the 6 leg joints and 2 wheel joints while clamping targets to enforce torque limits:

- **Leg joints** (`abad_L`, `hip_L`, `knee_L`, `abad_R`, `hip_R`, `knee_R` — indices `0, 1, 2, 4, 5, 6`):
  - Raw position target: $q_{\text{target}} = q_{\text{default}, i} + s_i a_i$, with $K_p = 42.0$, $K_d = 2.5$.
  - Clamped to $[q_i + (-\tau_{\max}^{\text{leg}} + K_d \dot{q}_i)/K_p,\; q_i + (\tau_{\max}^{\text{leg}} + K_d \dot{q}_i)/K_p]$ with $\tau_{\max}^{\text{leg}} = 80.0\text{ N}\cdot\text{m}$.
- **Wheel joints** (`wheel_L`, `wheel_R` — indices `3, 7`):
  - Raw velocity target: $\dot{q}_{\text{target}} = s_i a_i$, with $K_p = 0.0$, $K_d = 0.8$.
  - Clamped to $[\dot{q}_i - \tau_{\max}^{\text{wheel}} / K_d,\; \dot{q}_i + \tau_{\max}^{\text{wheel}} / K_d]$ with $\tau_{\max}^{\text{wheel}} = 40.0\text{ N}\cdot\text{m}$.
- **Safe shutdown**: On exit (`finally` block), the controller calls `_apply_safe_passive_damping()` (`Kp = 0.0`, `tau = 0.0`, pure passive damping).

## Configuration Reference (`getup_params.yaml`)

| Key | Value | Purpose |
| --- | --- | --- |
| `control.stiffness` / `damping` | `42.0` / `2.5` | Leg joint position PD gains |
| `control.wheel_joint_damping` | `0.8` | Wheel velocity gain |
| `control.action_scales` | `[0.35, 0.5, 0.5, 0.5, 0.35, 0.5, 0.5, 0.5]` | Per-joint action scale vector |
| `control.user_torque_limit` / `wheel_joint_torque_limit` | `80.0` / `40.0` | Leg & wheel torque limits (N·m) |
| `size.observations_size` / `obs_history_length` / `encoder_output_size` | `34` / `5` / `12` | ONNX I/O contract validated at startup |
| `deployment.warmup_policy_steps` | `31` | Zero-action warm-up steps (`0..30`, active at `31`) |
| `deployment.sim_policy_state_decimation` | `20` | Minimum MuJoCo states per policy step (`>= 20 × 1 ms = 20 ms`, nominal `50 Hz`) |
| `deployment.duplicate_history_samples` | `true` | Match training double-append cadence (`[o_{t-2}, o_{t-2}, o_{t-1}, o_{t-1}, o_t]`) |
| `deployment.accept_velocity_commands` | `false` | Keep velocity commands zeroed during fall recovery |
| `deployment.sensor_timeout_sec` | `0.25` | Freshness timeout threshold for `robot_state` and `imu_data` |
| `deployment.require_restart_after_sensor_timeout` | `true` | Keep passive damping latched until explicit restart/reset |
| `deployment.diagnostics_hz` | `1.0` | Console telemetry print frequency |
