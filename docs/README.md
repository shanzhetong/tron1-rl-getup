# Technical Documentation (`docs/`)

In-depth architectural, mathematical, and code-level documentation for the **tron1-rl-getup** wheel-foot reinforcement learning fall-recovery framework.

## Reading Guide

1. **System Overview & Quick Start** — Start with the repository root [`README.md`](../README.md) to clone, initialize submodules, and run the MuJoCo Sim2Sim demo.
2. **Methodology & Architecture** — Read [`methodology_and_architecture.md`](methodology_and_architecture.md) for:
   - Physical modeling of the 8-DOF WF_TRON1A wheel-foot platform (kinematics, mirrored joint axes, inertial/collision properties, quaternions, projected gravity)
   - Observation, action, and hybrid leg-position / wheel-velocity control formulation
   - 4-stage reward curriculum, decaying pull-up force guidance, leg-pose reset curriculum, and domain randomization
   - Concurrent Teacher-Student (CTS) + PPO training architecture
   - Isaac Gym to MuJoCo Sim2Sim physics and timing alignment
3. **Code Implementation Walkthrough** — Read [`code_implementation_guide.md`](code_implementation_guide.md) for:
   - End-to-end call chains and tensor shapes across `training/`, `export/`, `simulation/`, and `deployment/`
   - Exact file-to-equation mapping for environment stepping, CTS rollouts, PPO updates, ONNX export, and hybrid deployment
   - Step-by-step extension recipes for custom rewards, reset poses, and policy checkpoints

## Visual Assets (`docs/figures/`)

| File | Content |
| --- | --- |
| [`isaacgym_reset_poses.png`](figures/isaacgym_reset_poses.png) | Isaac Gym initial fallen reset poses of WF_TRON1A |
| [`isaacgym_standing.png`](figures/isaacgym_standing.png) | Isaac Gym multi-environment standing recovery |
| [`isaacgym_recovery_grid.png`](figures/isaacgym_recovery_grid.png) | Parallel batch fall-recovery evaluation grid in Isaac Gym |
| [`mujoco_side_fallen.png`](figures/mujoco_side_fallen.png) | MuJoCo side-lying initial pose (`GETUP_INIT_MODE=side`, $z = 0.10\text{ m}$) |
| [`mujoco_sim2sim_standing.png`](figures/mujoco_sim2sim_standing.png) | MuJoCo closed-loop Sim2Sim recovered standing pose (`RL_TYPE=getup_gym`) |
