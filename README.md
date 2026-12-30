# tron1-rl-getup

End-to-end reinforcement learning fall-recovery framework for the **LimX Dynamics TRON1 (WF_TRON1A)** 8-DOF wheel-foot bipedal robot — unifying **Isaac Gym CTS teacher-student training**, **verified standalone ONNX export**, **MuJoCo Sim2Sim verification**, and **safety-gated hybrid leg-position / wheel-velocity deployment** in a single repository.

<p align="center">
  <img src="docs/figures/isaacgym_recovery_grid.png" width="48%" alt="Isaac Gym Parallel Fall Recovery" />
  <img src="docs/figures/mujoco_sim2sim_standing.png" width="48%" alt="MuJoCo Sim2Sim Recovered Standing" />
</p>

## Highlights

- **Unified Training-to-Deployment Pipeline**: Consolidates RL training (`training/`), pre-trained checkpoints and ONNX models (`models/`), atomic verified ONNX export (`export/`), MuJoCo Sim2Sim physics (`simulation/`), and real-time hybrid deployment (`deployment/`).
- **Concurrent Teacher-Student (CTS) Distillation**: Trains a privileged Teacher encoder (`20 -> 12`) and a proprioceptive-history Student encoder (`170 -> 12`) jointly with PPO, so deployment relies solely on onboard IMU and joint encoders.
- **Stage-Wise Curriculum & Force Guidance**: Combines 4-stage height/reward progression (`0.30 -> 0.45 -> 0.60 -> 0.75 m`), decaying vertical pull-up assistance, leg-pose reset curriculum, PD gain randomization, and external force/velocity perturbations.
- **Physics-Aligned MuJoCo Sim2Sim & Safety Watchdog**: Applies in-memory collision-geometry and joint-armature (`0.001`) alignment (`GETUP_MODEL_VARIANT=getup_gym`) without modifying upstream submodules, pairs simulation-time policy decimation (nominal `50 Hz` policy / `200 Hz` low-level loop) with exact 31-step warm-up alignment, and enforces a dual-stream (`robot_state` + `imu_data`) freshness watchdog that latches zero-stiffness passive damping on sensor timeout.
- **Ready-to-Run Pre-Trained Weights**: Ships verified PyTorch checkpoints and ONNX inference models with SHA-256 manifests in [`models/manifest.json`](models/manifest.json).

---

## Repository Structure

```text
tron1-rl-getup/
├── README.md                            # Project overview & quick start
├── LICENSE                              # BSD-3-Clause & Apache-2.0 component licenses
├── .gitmodules                          # Official LimX Dynamics submodules (3 modules)
│
├── training/                            # Module 1: Isaac Gym RL training & evaluation
│   ├── README.md                        # Training setup, scripts & customization guide
│   ├── getup_gym/                       # Core RL package (with WF_TRON1A URDF/STL assets)
│   ├── scripts/                         # train.py, train_safe.sh, play.py, check_tron1_pose.py
│   ├── tests/                           # Unit tests for config, curriculum, loader & resume
│   └── setup.py                         # Editable Python package entry
│
├── models/                              # Module 2: Pre-trained checkpoints & ONNX weights
│   ├── README.md                        # Tensor I/O contract & SHA-256 verification
│   ├── manifest.json                    # Machine-readable specs & checksums
│   ├── checkpoints/                     # policy.pt, student_encoder.pt, teacher_encoder.pt
│   └── onnx/                            # policy.onnx, encoder.onnx
│
├── export/                              # Module 3: Atomic ONNX export & parity gate
│   ├── README.md                        # Export options, mandatory --sync-deploy gate
│   ├── export_onnx.py                   # Isaac-Gym-free exporter with atomic staging
│   └── tests/                           # Unit tests for fail-closed export gate
│
├── simulation/                          # Module 4: MuJoCo Sim2Sim environment
│   ├── README.md                        # Collision/armature alignment & reset modes
│   ├── LICENSE                          # Upstream Apache-2.0 license
│   ├── simulator.py                     # MuJoCo simulator (GETUP_MODEL_VARIANT / GETUP_INIT_MODE)
│   ├── robot-description/               # Submodule: limxdynamics/robot-description
│   └── limxsdk-lowlevel/                # Submodule: limxdynamics/limxsdk-lowlevel
│
├── deployment/                          # Module 5: Policy inference & hybrid controller
│   ├── README.md                        # 200Hz/50Hz loop, watchdog, history sync & hardware guide
│   ├── LICENSE                          # Upstream Apache-2.0 license
│   ├── main.py                          # Controller launcher
│   ├── controllers/                     # GetupWheelfootController.py, getup_params.yaml, WF_TRON1A models
│   ├── tests/                           # Unit tests for sensor watchdog & warm-up boundary
│   └── limxsdk-lowlevel/                # Submodule: limxdynamics/limxsdk-lowlevel
│
└── docs/                                # Module 6: Technical documentation & figures
    ├── README.md                        # Documentation index
    ├── methodology_and_architecture.md  # Modeling, rewards, CTS-PPO & Sim2Sim design
    ├── code_implementation_guide.md     # End-to-end codebase walkthrough & data flow
    └── figures/                         # Self-generated Isaac Gym & MuJoCo screenshots
```

---

## Quick Start

### 1. Clone with Submodules

```bash
git clone --recursive https://github.com/shanzhetong/tron1-rl-getup.git
cd tron1-rl-getup
```

If already cloned without `--recursive`:

```bash
git submodule update --init --recursive
```

### 2. Run MuJoCo Sim2Sim Closed-Loop Fall Recovery (Out of the Box)

Requires a Python environment with `mujoco`, `onnxruntime`, `numpy`, `scipy`, `pyyaml`, and `limxsdk >= 3.4.0`. The bundled submodule wheels are located at `simulation/limxsdk-lowlevel/python3/amd64/limxsdk-3.4.2-py3-none-any.whl` (or `deployment/limxsdk-lowlevel/python3/amd64/limxsdk-3.4.0-py3-none-any.whl`; compatible with `limxsdk >= 3.4.0`).

**Terminal 1 — Launch MuJoCo simulator from the side-lying initial pose:**

```bash
cd simulation
ROBOT_TYPE=WF_TRON1A GETUP_MODEL_VARIANT=getup_gym GETUP_INIT_MODE=side python simulator.py
```

**Terminal 2 — Launch the TRON1 get-up policy controller:**

```bash
cd deployment
ROBOT_TYPE=WF_TRON1A RL_TYPE=getup_gym python main.py
```

| Side-Lying Initial Pose (`GETUP_INIT_MODE=side`) | Recovered Standing Pose (`RL_TYPE=getup_gym`) |
| :---: | :---: |
| <img src="docs/figures/mujoco_side_fallen.png" width="420" alt="MuJoCo Side Fallen" /> | <img src="docs/figures/mujoco_sim2sim_standing.png" width="420" alt="MuJoCo Standing" /> |

> **Scope note**: `simulation/simulator.py` provides two built-in initial pose modes: `default` (XML upright pose) and `side` (side-lying fallen pose at $z = 0.10\text{ m}$). Randomized fallen leg configurations and curriculum reset distributions are implemented in the Isaac Gym training environment (`training/`). See [`simulation/README.md`](simulation/README.md) for adding custom MuJoCo initial poses.

### 3. Re-Export and Verify ONNX Models (No Isaac Gym Required)

```bash
# In an environment containing both PyTorch and ONNX Runtime:
python export/export_onnx.py --sync-deploy

# Or cross-verify from a PyTorch-only env using a deployment env's Python:
python export/export_onnx.py --sync-deploy --verify-python /path/to/deploy/bin/python
```

`export/export_onnx.py` stages exports in a temporary directory, requires `onnxruntime` numerical parity (`max_abs_error <= 1e-5` on zero and random inputs) before atomically replacing target files, and fails closed without modifying `models/onnx/` or `deployment/` if verification fails or `onnxruntime` is unavailable.

### 4. Evaluate or Train in Isaac Gym

Requires **NVIDIA Isaac Gym Preview 4** (external dependency obtained separately under NVIDIA's official license) and CUDA-enabled PyTorch:

```bash
pip install -e training --no-deps

# Cold-clone evaluation directly from bundled models/checkpoints/ (no logs/ required)
python training/scripts/play.py --task=Tron1WheelFoot --checkpoint-dir models/checkpoints

# Headless training (default task: Tron1WheelFoot)
python training/scripts/train.py --task=Tron1WheelFoot --headless --num_envs=1024

# Guarded launch wrapper
TASK=Tron1WheelFoot NUM_ENVS=1024 ./training/scripts/train_safe.sh

# Run unit tests
pytest training/tests
pytest export/tests
python -m unittest discover -s deployment/tests -v  # or: pytest deployment/tests
```

---

## Module Documentation Index

| Module | Document | Summary |
| --- | --- | --- |
| Training | [`training/README.md`](training/README.md) | Isaac Gym setup, `--checkpoint-dir` evaluation, CLI flags & customization |
| Models | [`models/README.md`](models/README.md) | Network dimensions, 34-dim obs / 8-dim action contract, SHA-256 verification |
| Export | [`export/README.md`](export/README.md) | Atomic staging, mandatory `--sync-deploy` parity gate, `--verify-python` |
| Simulation | [`simulation/README.md`](simulation/README.md) | In-memory URDF/MuJoCo alignment, `default`/`side` modes, extension guide |
| Deployment | [`deployment/README.md`](deployment/README.md) | 200 Hz / nominal 50 Hz loop, sensor watchdog, history layout, hardware guide |
| Deep Dive | [`docs/methodology_and_architecture.md`](docs/methodology_and_architecture.md) | Physics modeling, rewards, CTS-PPO, and Sim2Sim system design |
| Code Guide | [`docs/code_implementation_guide.md`](docs/code_implementation_guide.md) | Full-pipeline file map, tensor flow, and developer extension recipes |

---

## Codebase Lineage, References, and Acknowledgments

- **Training Framework Lineage**: `training/` builds directly upon ETH Zurich / NVIDIA `legged_gym` and `rsl_rl` alongside the upstream `BipedalWheeled` fall-recovery reinforcement learning codebase (`getup_gym`), extended with the `Tron1WheelFoot` task, URDF model (`WF_TRON1A` from LimX Dynamics public robot description assets), leg-pose reset curriculum, and evaluation tooling.
- **Simulation & Deployment Lineage**: `simulation/` is adapted from LimX Dynamics [`pointfoot-mujoco-sim`](https://github.com/limxdynamics/pointfoot-mujoco-sim) (upstream commit `305c24e`), and `deployment/` is adapted from LimX Dynamics [`rl-deploy-with-python`](https://github.com/limxdynamics/rl-deploy-with-python) (upstream commit `08b1f11`), with Apache-2.0 Section 4(b) modification notices in modified source headers and official submodules [`robot-description`](https://github.com/limxdynamics/robot-description) and [`limxsdk-lowlevel`](https://github.com/limxdynamics/limxsdk-lowlevel).
- **Academic References**:
  - H. Hou et al., *Robust Fall Recovery for Armless Bipedal-Wheeled Robots via Force-Guided Learning*.
  - H. Wang et al., *CTS: Concurrent Teacher-Student Reinforcement Learning for Legged Locomotion*, IEEE Robotics and Automation Letters (RA-L), 2024.
  - J. Schulman, F. Wolski, P. Dhariwal, A. Radford, and O. Klimov, *Proximal Policy Optimization Algorithms*, arXiv:1707.06347, 2017.
  - V. Makoviychuk et al., *Isaac Gym: High Performance GPU-Based Physics Simulation For Robot Learning*, NeurIPS Datasets and Benchmarks, 2021.

## License

Component-level open-source licensing: `training/`, `export/`, and `docs/` are licensed under **BSD-3-Clause** (preserving ETH Zurich, NVIDIA Corporation, and upstream copyright notices); `simulation/` and `deployment/` retain their upstream **Apache-2.0** licenses (with Section 4(b) modification headers). All 5 figures in `docs/figures/` are self-generated simulator screenshots from this repository. See [`LICENSE`](LICENSE), [`simulation/LICENSE`](simulation/LICENSE), and [`deployment/LICENSE`](deployment/LICENSE) for complete terms.
