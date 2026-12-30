# Training Module (`training/`)

Isaac Gym GPU-parallel reinforcement learning environment and training suite for the **WF_TRON1A** 8-DOF wheel-foot bipedal fall-recovery task (`Tron1WheelFoot`).

<p align="center">
  <img src="../docs/figures/isaacgym_reset_poses.png" width="44%" alt="Isaac Gym Reset Poses" />
  <img src="../docs/figures/isaacgym_standing.png" width="52%" alt="Isaac Gym Standing Recovery" />
</p>

## Directory Layout

```text
training/
├── getup_gym/
│   ├── algorithms/       # TSPPO (PPO with optional force guidance), EncoderMSE
│   ├── common/           # TaskRegistry, CLI helpers, checkpoint_loader, reward manager & functions, terrain
│   ├── envs/             # LeggedRobot base class and tron1_wheelfoot/{config.py, env.py}
│   ├── modules/          # ActorCritic, TeacherEncoder, StudentEncoder
│   ├── robots/WF_TRON1A/ # URDF and STL visual/collision meshes (~20 MB, LimX public asset)
│   ├── runners/          # OnPolicyRunner (CTS teacher-student training & checkpointing)
│   ├── storage/          # RolloutStorage, EncoderStorage
│   ├── utils/registry.py # Default registration of task "Tron1WheelFoot"
│   └── reset_curriculum.py
├── scripts/
│   ├── train.py          # Main training entry point
│   ├── train_safe.sh     # GPU/CUDA pre-flight check + headless training wrapper
│   ├── play.py           # Policy evaluation supporting --checkpoint-dir or logs/ runs
│   └── check_tron1_pose.py # Static URDF joint-pose preview utility
├── tests/                # Pytest unit tests (config, curriculum, resume, standalone loader)
└── setup.py              # Editable Python package definition
```

## Installation

Prepare a Python 3.8 environment with **NVIDIA Isaac Gym Preview 4** (obtained separately under NVIDIA's official license) and CUDA-enabled PyTorch installed, then install the package in editable mode from the repository root:

```bash
pip install -e training --no-deps
```

> **Import order requirement**: Isaac Gym requires `import isaacgym` before `import torch`. All training scripts (`train.py`, `play.py`, `check_tron1_pose.py`) and `registry.py` enforce this order automatically.

## Running Evaluation, Training, and Tests

### 1. Cold-Clone Evaluation from Bundled Checkpoints (No `logs/` Required)

A fresh clone of this repository includes verified PyTorch weights under `models/checkpoints/` (`policy.pt`, `student_encoder.pt`, and optional `teacher_encoder.pt`). Run `play.py` directly without creating a `logs/` directory:

```bash
python training/scripts/play.py \
  --task=Tron1WheelFoot \
  --checkpoint-dir models/checkpoints
```

Expected file naming inside `--checkpoint-dir`:
- `policy.pt` (required) — Actor-Critic weights and training iteration metadata
- `student_encoder.pt` (required for CTS) — Student proprioceptive-history encoder weights
- `teacher_encoder.pt` (optional) — Teacher privileged encoder weights

### 2. Evaluate a Local Training Run under `training/logs/`

Backward-compatible evaluation from `training/logs/Tron1WheelFoot/<run_dir>/` remains unchanged:

```bash
python training/scripts/play.py --task=Tron1WheelFoot --load_run=<run_dir> --checkpoint=<iter>
```

`play.py` sets `num_envs_teacher = 0` (pure Student deployment mode), prints real-time torque statistics, and reports sustained get-up success rates and rise times.

### 3. Train `Tron1WheelFoot`

```bash
# Headless training (default: 1024 envs = 768 teacher + 256 student)
python training/scripts/train.py --task=Tron1WheelFoot --headless --num_envs=1024

# Resume from the latest run under training/logs/Tron1WheelFoot/
python training/scripts/train.py --task=Tron1WheelFoot --headless --resume

# Guarded wrapper checking nvidia-smi and torch.cuda before launch
TASK=Tron1WheelFoot NUM_ENVS=1024 GPU=0 ./training/scripts/train_safe.sh
```

Checkpoints and TensorBoard logs are written to `training/logs/Tron1WheelFoot/<timestamp>_<run_name>/`, saving:
- `model_<iter>.pt` (Actor-Critic policy & optimizer state)
- `teacher_encoder_model/model_<iter>.pt`
- `student_encoder_model/model_<iter>.pt`

### 4. Preview Joint Kinematics

```bash
python training/scripts/check_tron1_pose.py --abad 0.0 --hip -0.35 --knee 0.75 --fix_base
```

### 5. Run Unit Tests

```bash
pytest training/tests
```

## Key Configuration & Customization Guide

All primary task parameters are defined in [`getup_gym/envs/tron1_wheelfoot/config.py`](getup_gym/envs/tron1_wheelfoot/config.py) (`Tron1WheelFootCfg` and `Tron1WheelFootPPO`):

| Customization Goal | Class / Section | Key Parameters |
| --- | --- | --- |
| Adjust parallel environments & CTS split | `Tron1WheelFootCfg.env` | `num_envs = 1024`, `num_envs_teacher = 768`, `episode_length_s = 20`, `unactuated_timesteps = 30` (31 zero-action steps: `0..30`) |
| Modify PD gains, control mode, or action scaling | `Tron1WheelFootCfg.control` | `control_type = {"abad":"P","hip":"P","knee":"P","wheel":"V"}`, `stiffness`, `damping`, `action_scale`, `decimation = 4` |
| Tune stage-wise rewards | `Tron1WheelFootCfg.rewards` | `reward_group_1` through `reward_group_4` |
| Adjust height & pull-up curriculum | `Tron1WheelFootCfg.rewards.curriculum` | `target_height = [0.3, 0.45, 0.6, 0.75]`, `using_pull_up`, `base_pull_up_max = 500.0`, `pull_up_end_epochs = 3000` |
| Extend fallen reset poses | `Tron1WheelFootCfg.init_state` & `env.py:_reset_dofs` / `_reset_root_states` | `pos`, `rot` (`xyzw`), `default_joint_angles`, `second_leg_pose_curriculum` |
| Configure domain randomization & pushes | `Tron1WheelFootCfg.domain_rand` | `friction_range`, `added_mass_range`, `kp_range`, `kd_range`, `push_start_epoch = 4500`, `force_push_start_epoch = 4000` |
| Adjust PPO / CTS encoder hyperparameters | `Tron1WheelFootPPO.runner` | `policy_config`, `algorithm_config`, `encoder_training_setting`, `max_iterations = 7500` |

> **Important**: Whenever `action_scale`, `default_joint_angles`, `stiffness`, `damping`, observation layout, or `obs_history_length` are modified for a new training run, mirror those values in `deployment/controllers/model/WF_TRON1A/getup_params.yaml` before Sim2Sim or hardware deployment.
