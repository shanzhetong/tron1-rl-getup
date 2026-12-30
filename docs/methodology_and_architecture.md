# Methodology and System Architecture

This document presents the physical modeling, reinforcement learning formulation, curriculum design, Concurrent Teacher-Student (CTS) training architecture, and Sim2Sim alignment strategy implemented in **tron1-rl-getup** for the **LimX Dynamics WF_TRON1A** 8-DOF wheel-foot bipedal robot.

---

## 1. Problem Formulation and Physical Characteristics

### 1.1 Why Wheel-Foot Fall Recovery Is Challenging

Unlike wheeled mobile bases (which are statically stable) or flat-footed humanoids (which can establish wide support polygons with sole contact), a bipedal wheel-foot robot such as **WF_TRON1A** faces three coupled mechanical difficulties when recovering from a fallen posture:

1. **Line/Point Rolling Support**: Contact occurs along narrow cylindrical wheel rims rather than flat soles. If wheel torques and hip/knee extensions are not coordinated, the wheels slip out from underneath the center of mass (CoM) during push-off.
2. **High Torso Mass Ratio**: The torso (`base_Link`, `9.585 kg`) accounts for **43.0%** of the robot's total mass (`22.273 kg`). Lifting the torso from a horizontal height of $z \approx 0.10\text{ m}$ to an upright standing height of $z \approx 0.75\text{ m}$ requires sustained, multi-joint coordination near actuator limits (`80 N·m` for leg joints, `40 N·m` for wheels).
3. **Partial Observability on Hardware**: A deployed robot has access only to onboard proprioception (IMU orientation/angular velocity and joint encoders) and cannot directly observe global height, ground contact forces, or exact friction/mass parameters.

### 1.2 Kinematic and Inertial Model (`WF_TRON1A`)

The training asset (`training/getup_gym/robots/WF_TRON1A/urdf/robot.urdf`) models 9 rigid bodies (`base_Link` plus 4 links per leg) and 8 actuated revolute joints:

| Index | Joint Name | Parent / Child Axis | Effort Limit | Velocity Limit | Default Angle (rad) | Control Mode |
| :---: | --- | :---: | :---: | :---: | :---: | :---: |
| 0 | `abad_L_Joint` | `+x` (`[1, 0, 0]`) | `80.0 N·m` | `15.0 rad/s` | `0.00` | Position PD |
| 1 | `hip_L_Joint` | `+y` (`[0, 1, 0]`) | `80.0 N·m` | `15.0 rad/s` | `-0.35` | Position PD |
| 2 | `knee_L_Joint` | `-y` (`[0, -1, 0]`) | `80.0 N·m` | `15.0 rad/s` | `+0.75` | Position PD |
| 3 | `wheel_L_Joint` | `+y` (`[0, 1, 0]`) | `40.0 N·m` | `40.0 rad/s` | `0.00` | Velocity |
| 4 | `abad_R_Joint` | `+x` (`[1, 0, 0]`) | `80.0 N·m` | `15.0 rad/s` | `0.00` | Position PD |
| 5 | `hip_R_Joint` | `-y` (`[0, -1, 0]`) | `80.0 N·m` | `15.0 rad/s` | `+0.35` | Position PD |
| 6 | `knee_R_Joint` | `+y` (`[0, 1, 0]`) | `80.0 N·m` | `15.0 rad/s` | `-0.75` | Position PD |
| 7 | `wheel_R_Joint` | `+y` (`[0, 1, 0]`) | `40.0 N·m` | `40.0 rad/s` | `0.00` | Velocity |

**Mirrored Left/Right Axes**: Notice that `hip_R_Joint` and `knee_R_Joint` have inverted rotation axes relative to `hip_L_Joint` and `knee_L_Joint`. Consequently, a physically symmetric standing stance uses opposite numerical signs on the right leg (`hip_L = -0.35, knee_L = +0.75` vs. `hip_R = +0.35, knee_R = -0.75`).

### 1.3 Orientation Representation and Projected Gravity

Because a fallen robot can traverse roll and pitch angles near $\pm 90^\circ$ where Euler angles suffer from gimbal lock and discontinuities, base orientation is represented internally by a unit quaternion $q$ and presented to the policy via the **projected gravity vector** in the body frame:

$$\mathbf{g}_b = R(q)^{-1} \begin{bmatrix} 0 \\ 0 \\ -1 \end{bmatrix}$$

- When upright, $\mathbf{g}_b = [0, 0, -1]^\top$.
- When lying on its side or tilted by $-90^\circ$ about the $y$-axis (e.g. `rot = [0, -0.7071068, 0, 0.7071068]` in Isaac Gym `xyzw`, or `[0.7071068, 0, -0.7071068, 0]` in MuJoCo `wxyz`), gravity projects onto the body horizontal plane, giving the policy a smooth, yaw-invariant tilt signal.

---

## 2. MDP Formulation: Observations, Actions, and Control Timing

### 2.1 Multi-View Observation Design

Training and deployment use four structured observation spaces tailored to each network's role:

1. **Actor Proprioceptive Observation (`obs`, 34-dim)**:
   - `[0:3]`: Zeroed base linear velocity slot (eliminates reliance on noisy or unavailable linear-velocity estimators during deployment).
   - `[3:6]`: Body-frame angular velocity $\boldsymbol{\omega}_b \times 0.25$.
   - `[6:9]`: Projected gravity vector $\mathbf{g}_b$.
   - `[9:12]`: Scaled velocity commands $[v_x, v_y, \omega_z] \odot [2.0, 2.0, 0.25]$ (zeroed during standalone fall recovery).
   - `[12:18]`: Left and right **leg** joint position offsets relative to `default_joint_angles` (`q[0:3] - q_def[0:3]`, `q[4:7] - q_def[4:7]`), scaled by `1.0`. Wheel positions are intentionally omitted because wheels rotate continuously without meaningful wrap-around angles.
   - `[18:26]`: All 8 joint velocities $\dot{\mathbf{q}} \times 0.05$.
   - `[26:34]`: Previous applied policy action $\mathbf{a}_{t-1}$.
   - All entries are clipped to $[-100, 100]$, with uniform sensor noise injected during training (`dof_pos: 0.04`, `dof_vel: 0.06`, `ang_vel: 0.05`, `gravity: 0.05`).

2. **Student Encoder History (`student_encoder_obs`, 170-dim)**:
   - Concatenation of `5` history slots (`5 × 34 = 170`). Because the environment appends the current observation twice per policy step (`duplicate_history_samples: true`), the 5 slots fed to `StudentEncoder` at policy step $t$ store the temporal pattern `[o_{t-2}, o_{t-2}, o_{t-1}, o_{t-1}, o_t]`, enabling the encoder to infer contact transitions, inertia, and velocity trends purely from proprioception.

3. **Teacher Encoder Privileged State (`teacher_encoder_obs`, 20-dim, training only)**:
   - Left wheel 3D contact force (`3`) + right wheel 3D contact force (`3`) + scaled base height $0.4 h_{\text{base}}$ (`1`) + 13-dim root state `[pos(3), quat(4), lin_vel(3), ang_vel(3)]` (`13`).

4. **Critic Privileged Observation (`privileged_obs`, 222-dim, training only)**:
   - Full 34-dim observation with true scaled base linear velocity restored in `[0:3]`, concatenated with a `17 × 11 = 187` terrain height grid around the robot and scalar `base_height` (`1`). Concatenated with the 12-dim latent vector, the Critic consumes `234` features.

### 2.2 Hybrid Leg-Position / Wheel-Velocity Action Space

The Actor outputs an 8-dimensional action $\mathbf{a} \in \mathbb{R}^8$ (clipped to $[-50, 50]$) scaled element-wise by $\mathbf{s} = [0.35, 0.5, 0.5, 0.5, 0.35, 0.5, 0.5, 0.5]$:

- **Leg joints** ($j \in \{0, 1, 2, 4, 5, 6\}$, Position PD):
  $$\tau_j = K_p \left(q_{\text{default}, j} + s_j a_j - q_j\right) - K_d \dot{q}_j, \quad K_p = 42.0,\; K_d = 2.5$$
- **Wheel joints** ($j \in \{3, 7\}$, Velocity Control):
  $$\tau_j = K_{v} \left(s_j a_j - \dot{q}_j\right), \quad K_{v} = 0.8$$
- Torques are clamped to actuator limits: $|\tau_{\text{leg}}| \le 80\text{ N}\cdot\text{m}$ and $|\tau_{\text{wheel}}| \le 40\text{ N}\cdot\text{m}$.

### 2.3 Control Hierarchy and Timing

| Loop | Training (Isaac Gym) | Sim2Sim (MuJoCo + Python) | Hardware Deployment |
| --- | --- | --- | --- |
| Physics / Low-level loop | `200 Hz` (`dt = 5 ms`) | MuJoCo `1000 Hz` (`1 ms`), controller `200 Hz` | `200 Hz` (`5 ms`) |
| Nominal policy inference rate | `50 Hz` (`decimation = 4`) | Nominal `50 Hz` (`>= 20` simulator state callbacks per update) | Nominal `50 Hz` (`decimation = 4`) |
| Initial unactuated warm-up | `31` policy steps (`real_episode_length_buf > 30`, indices `0..30`) | `31` policy steps (`warmup_policy_steps = 31`, indices `0..30`) | `31` policy steps (`warmup_policy_steps = 31`, indices `0..30`) |
| Episode horizon | `20 s` (`1000` policy steps) | Continuous closed-loop | Continuous closed-loop |

---

## 3. Stage-Wise Reward and Curriculum Architecture

### 3.1 Four-Stage Reward Progression

Asking a fallen robot to immediately satisfy strict upright posture, low energy, zero wheel spin, and narrow foot alignment causes exploration to stall in a safe lying local optimum. Instead, `Tron1WheelFootCfg.rewards` organizes rewards into four progressive stages indexed by current curriculum height targets $[0.30, 0.45, 0.60, 0.75]\text{ m}$:

1. **Stage 1 (`reward_group_1`, target $0.30\text{ m}$ — Establish Wheel Support & Lift Off Ground)**:
   - Emphasizes wheel ground contact (`rew_wheel_contact_force: +4.0`), base height progress (`track_base_height_exp: +2.0`), no-fly penalty (`-2.0`), and moderate posture/femur-bias shaping while keeping torque and velocity penalties light.
2. **Stage 2 (`reward_group_2`, target $0.45\text{ m}$ — Raise Torso & Clear Torso Ground Contact)**:
   - Strongly increases height tracking (`+8.0`) and base orientation penalty (`-5.0`), introduces `torso_contact_force (-0.005)` and `pen_wheel_vel_l2 (-0.002)` to discourage torso dragging and wheel runaway.
3. **Stage 3 (`reward_group_3`, target $0.60\text{ m}$ — Approach Upright Standing)**:
   - Tightens orientation alignment (`-6.0`, yaw-z `-1.0`), joint pose regularization (`-0.14`), link collision avoidance (`collision: -0.5`), and joint acceleration damping (`-2.5e-6`).
4. **Stage 4 (`reward_group_4`, target $0.75\text{ m}$ — Stable, Quiet, Hardware-Safe Standing)**:
   - Activates stationary standing velocity tracking (`track_stand_lin_vel_xy_exp: +3.0`, `track_stand_ang_vel_yaw_exp: +2.0`), strong upright regularization (`pen_base_orientation_l2: -15.0`), joint/torque limit barriers (`pen_dof_pos_limits: -5.0`, `pen_torque_limits: -0.05`), action rate & smoothness penalties (`-0.15`, `-0.04`), feet distance & x-alignment (`-3.0`, `-2.1`), wheel damping (`-0.014` standing), and collision penalty (`-2.0`).

### 3.2 Coordinated Multi-Axis Curriculum

Five curricula evolve automatically with training iteration $k$ (`max_iterations = 7500`):

- **Pull-Up Force Guidance Curriculum**: In early iterations, an upward virtual pull-up force helps the fallen robot discover feasible lifting trajectories:
  $$F_{\text{pull}}(h, k) = \operatorname{clip}\!\left(\frac{h_{\text{target}} - h}{h_{\text{target}}} \cdot F_{\max} \cdot \operatorname{clip}\!\left(\frac{K_{\text{end}} - k}{K_{\text{end}}}, 0, 1\right),\; 0,\; F_{\max}\right)$$
  with $F_{\max} = 500\text{ N}$, $h_{\text{target}} = 0.75\text{ m}$, and $K_{\text{end}} = 3000$. After iteration `3000` (and during all evaluation and Sim2Sim/hardware runs), external assistance is strictly zero.
- **Stage Height & Reward Curriculum**: Advances per-environment target height through `[0.30, 0.45, 0.60, 0.75] m` and selects the corresponding reward group.
- **Leg-Pose Reset Curriculum (`second_leg_pose_curriculum`)**: Beyond randomized scaling (`0.1`–`1.5×`) of default joint angles at reset, an alternate folded leg pose (`[0, 0.35, -0.75, 0, 0, -0.35, 0.75, 0]`) is introduced starting at iteration `2000` (`5%`) and linearly ramped to `25%` by iteration `4000`, improving recovery robustness across varied leg landings.
- **External Perturbation Curriculum**: Applies random external torso force pushes (`±100 N` in $x, y$ every `10 s`) starting at iteration `4000` and velocity pushes (`±1.0 m/s` every `10 s`) starting at iteration `4500`.
- **Domain Randomization**: Active throughout training over ground friction (`[0.1, 1.2]`), added torso mass (`[-0.1, 1.2] kg`), CoM offsets (`±2 cm` in $x$, `±1 cm` in $y, z$), and per-episode PD gain randomization (`±10%` on leg `Kp`/`Kd` and wheel `Kv`).

---

## 4. Concurrent Teacher-Student (CTS) and PPO Architecture

```mermaid
flowchart LR
    subgraph Train["Parallel Training (1024 Envs)"]
        TEnv["Teacher Envs (768)<br/>Privileged State (20)"] --> TEnc["TeacherEncoder<br/>MLP [256,128] -> st (12)"]
        SEnv["Student Envs (256)<br/>5-Frame History (170)"] --> SEnc["StudentEncoder<br/>MLP [256,128] -> zt (12)"]
        TEnc -->|"MSE Distillation<br/>(stop-grad target)"| SEnc
        TEnc --> Cat["Concat [latent(12), obs(34)] = 46"]
        SEnc --> Cat
        Cat --> Actor["Shared Actor MLP<br/>[512,256,128] -> Action (8)"]
        Priv["Critic Input (234)<br/>[latent(12), priv_obs(222)]"] --> Critic["Shared Critic MLP<br/>[512,256,128] -> Value (1)"]
    end

    subgraph Deploy["Deployment (ONNX Runtime)"]
        Hist["5-Frame Proprioceptive<br/>History Buffer (170)"] --> ONNXEnc["encoder.onnx<br/>-> zt (12)"]
        ONNXEnc --> CatD["Concat [zt(12), obs(34)] = 46"]
        ObsD["Current Obs (34)"] --> CatD
        CatD --> ONNXPol["policy.onnx<br/>-> Action (8)"]
    end
```

### 4.1 Why Concurrent Training Instead of Two-Stage DAgger

In **Concurrent Teacher-Student (CTS)**, `768` environments run through the privileged `TeacherEncoder` (`20 -> 12`) while `256` environments run simultaneously through the proprioceptive-history `StudentEncoder` (`170 -> 12`), both feeding a **shared Actor-Critic** (`[512, 256, 128]` with `ELU`):

- **Joint Policy Optimization (`TSPPO`)**: All `1024` environments collect `24`-step rollouts (`24,576` transitions per iteration), compute Generalized Advantage Estimation ($\gamma = 0.99$, $\lambda = 0.95$), and update Actor, Critic, and `TeacherEncoder` via clipped PPO ($\epsilon = 0.2$, `5` epochs, `8` mini-batches, adaptive learning rate targeting `desired_kl = 0.01`, entropy coefficient `0.003`).
- **Latent Distillation (`EncoderMSE`)**: In parallel, `StudentEncoder` minimizes MSE against the detached Teacher latent (`lr = 1e-3`, `5` epochs, `8` mini-batches, gradient clip `0.8`), ensuring the Student latent space tracks privileged dynamics while the shared Actor co-adapts to Student latent imperfections.
- **Zero Privileged Dependencies at Deployment**: Once trained, only `StudentEncoder` (`encoder.onnx`) and the `Actor` branch (`policy.onnx`) are exported.

---

## 5. Sim2Sim Alignment and Scope Boundaries

Transferring a dynamic fall-recovery policy from **Isaac Gym (PhysX)** to **MuJoCo** requires careful alignment across four layers:

1. **In-Memory Physics Alignment (`simulation/simulator.py`)**: Setting `GETUP_MODEL_VARIANT=getup_gym` overrides MuJoCo joint armature to `0.001` (`dof_armature[6:] = 0.001`) and adjusts `abad`, `hip`, and `wheel` collision geoms to match the training URDF without modifying the official `robot-description` submodule.
2. **Simulation-Time Policy Cadence (`deployment/controllers/GetupWheelfootController.py`)**: Because MuJoCo executes at `1 ms` (`1000 Hz`) while viewer rendering may slow wall-clock time, simulation mode triggers a policy inference whenever at least `sim_policy_state_decimation = 20` simulator state callbacks have arrived (`>= 20 ms`, nominal `50 Hz`), preserving simulated-time control cadence.
3. **History Buffer & Warm-Up Synchronization**: Under `obs_history_length = 5` and `duplicate_history_samples: true`, the controller appends $o_t$ before and after inference to reproduce the training environment's 5-slot history pattern `[o_{t-2}, o_{t-2}, o_{t-1}, o_{t-1}, o_t]`. Setting `warmup_policy_steps = 31` aligns exactly with training's `real_episode_length_buf > 30` (zero actions on indices `0..30`, active starting at `31`).
4. **Torque-Clamped Hybrid Actuation & Sensor-Freshness Safety Watchdog**: Leg position targets and wheel velocity targets are clamped dynamically against `80 N·m` and `40 N·m` envelopes using measured joint states $(q, \dot{q})$. Both `robot_state` and `imu_data` streams are monitored against `sensor_timeout_sec = 0.25 s`; if either stream stalls, the controller latches zero-stiffness passive damping (`Kp = 0`, `tau = 0`, `Kd_leg = 2.5`, `Kd_wheel = 0.8`) until an explicit restart/reset.

| Isaac Gym Parallel Recovery | MuJoCo Closed-Loop Standing |
| :---: | :---: |
| <img src="figures/isaacgym_standing.png" width="420" alt="Isaac Gym Standing" /> | <img src="figures/mujoco_sim2sim_standing.png" width="420" alt="MuJoCo Standing" /> |

**Functional Scope Note**: Randomized multi-pose fallen initialization and curriculum leg-fold resets reside in `training/getup_gym/envs/tron1_wheelfoot/env.py`. In MuJoCo, `simulation/simulator.py` ships with two built-in initial configurations (`GETUP_INIT_MODE=default` for upright XML reset and `GETUP_INIT_MODE=side` for the side-lying fallen reset at $z = 0.10\text{ m}$); additional fallen poses can be added directly in `apply_initial_pose()`.

---

## 6. Codebase Lineage and Academic References

- **Codebase Lineage**: `training/` builds directly upon ETH Zurich / NVIDIA `legged_gym` and `rsl_rl` as well as the upstream `BipedalWheeled` fall-recovery baseline (`getup_gym`); `simulation/` and `deployment/` are adapted from LimX Dynamics `pointfoot-mujoco-sim` (`305c24e`) and `rl-deploy-with-python` (`08b1f11`), using LimX Dynamics `WF_TRON1A` robot description assets. NVIDIA Isaac Gym Preview 4 is an external dependency installed separately under NVIDIA's official license.

1. H. Hou et al., *Robust Fall Recovery for Armless Bipedal-Wheeled Robots via Force-Guided Learning*.
2. H. Wang et al., *CTS: Concurrent Teacher-Student Reinforcement Learning for Legged Locomotion*, IEEE Robotics and Automation Letters (RA-L), 2024.
3. J. Schulman, F. Wolski, P. Dhariwal, A. Radford, and O. Klimov, *Proximal Policy Optimization Algorithms*, arXiv:1707.06347, 2017.
4. V. Makoviychuk et al., *Isaac Gym: High Performance GPU-Based Physics Simulation For Robot Learning*, NeurIPS Datasets and Benchmarks, 2021.
5. E. Todorov, T. Erez, and Y. Tassa, *MuJoCo: A Physics Engine for Model-Based Control*, IEEE/RSJ IROS, 2012.
