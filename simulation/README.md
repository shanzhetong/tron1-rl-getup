# MuJoCo Simulation Module (`simulation/`)

MuJoCo Sim2Sim physics simulator for the **WF_TRON1A** wheel-foot robot, adapted from LimX Dynamics [`pointfoot-mujoco-sim`](https://github.com/limxdynamics/pointfoot-mujoco-sim) (upstream commit `305c24e`) with in-memory URDF alignment and opt-in fallen initial pose support.

## Directory Layout

```text
simulation/
├── README.md
├── LICENSE                    # Upstream Apache-2.0 license
├── simulator.py               # MuJoCo physics loop & LimX SDK UDP bridge
├── robot-description/         # Submodule: official robot XML/URDF/meshes
└── limxsdk-lowlevel/          # Submodule: LimX low-level Python/C++ SDK
```

> **Note on joystick utility**: Because standalone TRON1 fall recovery operates with zeroed velocity commands, the optional `robot-joystick` utility binary is not required and is intentionally excluded from `.gitmodules`.

## Setup

1. Ensure submodules are initialized from the repository root:

```bash
git submodule update --init --recursive
```

2. Install Python dependencies and the LimX low-level Python SDK. On Linux x86_64, `simulation/limxsdk-lowlevel/python3/amd64/` bundles `limxsdk-3.4.2-py3-none-any.whl` (compatible with `limxsdk >= 3.4.0`):

```bash
pip install mujoco numpy
pip install simulation/limxsdk-lowlevel/python3/amd64/limxsdk-3.4.2-py3-none-any.whl
```

(For `aarch64` or Windows hosts, install the corresponding wheel under `simulation/limxsdk-lowlevel/python3/`.)

## Running the Simulator

Launch from the `simulation/` directory:

```bash
# Side-lying fallen initial pose with getup_gym physics alignment (recommended for Sim2Sim)
ROBOT_TYPE=WF_TRON1A GETUP_MODEL_VARIANT=getup_gym GETUP_INIT_MODE=side python simulator.py

# Default upright XML pose with getup_gym physics alignment
ROBOT_TYPE=WF_TRON1A GETUP_MODEL_VARIANT=getup_gym GETUP_INIT_MODE=default python simulator.py

# Official LimX XML model without overrides
ROBOT_TYPE=WF_TRON1A GETUP_MODEL_VARIANT=official GETUP_INIT_MODE=default python simulator.py
```

By default, `simulator.py` binds to `127.0.0.1` and exchanges `RobotState`, `ImuData`, and `RobotCmd` messages with `deployment/main.py` via LimX SDK. Pass an IP argument (`python simulator.py <ip>`) to override the address.

## Sim2Sim Physics Alignment (`GETUP_MODEL_VARIANT=getup_gym`)

To bridge dynamics discrepancies between the Isaac Gym training URDF (`training/getup_gym/robots/WF_TRON1A/urdf/robot.urdf`) and the official MuJoCo XML (`robot-description/pointfoot/WF_TRON1A/xml/robot.xml`) **without modifying the `robot-description` submodule**, `SimulatorMujoco.apply_model_variant()` applies the following overrides in memory after loading `robot.xml`:

1. **Joint Armature**: Sets `mujoco_model.dof_armature[6:] = 0.001` for all 8 actuated joints, matching `Tron1WheelFootCfg.asset.armature = 0.001` in Isaac Gym.
2. **Collision Geometry Alignment**: Updates collision geom positions, orientations, and sizes to match the training URDF:
   - `abad_L_collision` / `abad_R_collision`: `pos = [0.03, 0.0, 0.0]`, normalized `quat = [0.500398, 0.5, 0.499602, 0.5]`
   - `hip_L_collision`: `pos = [-0.1, -0.03, -0.14]`; `hip_R_collision`: `pos = [-0.1, 0.03, -0.14]`
   - `wheel_L_collision`: `pos = [0.0, 0.00707, 0.0]`, `size = [0.127, 0.025, 0.0]`
   - `wheel_R_collision`: `pos = [0.0, -0.00707, 0.0]`, `size = [0.127, 0.025, 0.0]`
3. **Visual Distinction**: Colors the wheel meshes orange (`rgba = [1.0, 0.423529, 0.0392157, 1.0]`) and hides overlapping collision wheel cylinders for clear visual inspection.

## Initial Pose Modes (`GETUP_INIT_MODE`)

`SimulatorMujoco.apply_initial_pose()` provides two built-in initial configurations:

| Mode | Description | Root Pose (`[x, y, z, qw, qx, qy, qz]`) | Joint Angles (`qpos[7:15]`) |
| --- | --- | --- | --- |
| `default` | Standard upright pose defined in `robot.xml` | XML default | XML default |
| `side` | Side-lying fallen pose matching `Tron1WheelFootCfg.init_state` | `[0, 0, 0.1, 0.7071068, 0, -0.7071068, 0]` | `[0, -0.35, 0.75, 0, 0, 0.35, -0.75, 0]` |

> **Important implementation detail**: `apply_initial_pose()` writes directly to `mujoco_data.qpos` rather than `mujoco_model.qpos0`, because MuJoCo interprets `qpos0` as the hinge-joint kinematic reference frame. Modifying `qpos0` would offset reported joint readings relative to the physical link pose.

> **Multi-pose scope boundary**: Randomized multi-pose fallen reset distributions and the second-leg reset curriculum are implemented in the Isaac Gym training environment (`training/getup_gym/envs/tron1_wheelfoot/env.py`). MuJoCo `simulator.py` provides `default` and `side` out of the box.

### Adding Custom Fallen Initial Poses

To add another initial pose (for example, supine, prone, or mirrored leg folds):

1. Open `simulation/simulator.py` and locate `apply_initial_pose()`.
2. Add a new branch for your `init_mode` name (e.g. `"back"` or `"side_alt"`).
3. Define a 15-element `initial_qpos` array in MuJoCo order:
   - `qpos[0:3]`: base position `[x, y, z]` in meters
   - `qpos[3:7]`: unit quaternion `[w, x, y, z]` (note MuJoCo uses `wxyz`, whereas Isaac Gym uses `xyzw`)
   - `qpos[7:15]`: `[abad_L, hip_L, knee_L, wheel_L, abad_R, hip_R, knee_R, wheel_R]` in radians
4. Call `mujoco.mj_resetData`, assign `qpos`, zero `qvel` and `ctrl`, and run `mujoco.mj_forward`.
