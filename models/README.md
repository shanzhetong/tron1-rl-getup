# Pre-Trained Models (`models/`)

Verified PyTorch training checkpoints and ready-to-deploy ONNX inference weights for the **WF_TRON1A** fall-recovery policy, accompanied by machine-readable metadata in [`manifest.json`](manifest.json).

## Directory Contents

```text
models/
├── README.md
├── manifest.json                   # Tensor specs, control contract & SHA-256 checksums
├── checkpoints/
│   ├── policy.pt                   # Actor-Critic PyTorch checkpoint
│   ├── student_encoder.pt          # Student proprioceptive-history encoder checkpoint
│   └── teacher_encoder.pt          # Teacher privileged-state encoder checkpoint
└── onnx/
    ├── policy.onnx                 # Deployable Actor network (opset 11)
    └── encoder.onnx                # Deployable Student encoder network (opset 11)
```

## Network Specifications

All MLP networks use `ELU` activations and `float32` tensors:

| Model | Input Tensor | Input Shape | Hidden Layers | Output Tensor | Output Shape | Used At |
| --- | --- | --- | --- | --- | --- | --- |
| `onnx/encoder.onnx` (`student_encoder.pt`) | `student_encoder_input` | `[1, 170]` | `[256, 128]` | `zt` | `[1, 12]` | Training & Deployment |
| `onnx/policy.onnx` (`policy.pt` actor) | `observation` | `[1, 46]` | `[512, 256, 128]` | `action` | `[1, 8]` | Training & Deployment |
| `checkpoints/teacher_encoder.pt` | privileged teacher obs | `[1, 20]` | `[256, 128]` | `st` | `[1, 12]` | Training Only |
| `checkpoints/policy.pt` (critic) | `[latent, privileged_obs]` | `[1, 234]` | `[512, 256, 128]` | value | `[1, 1]` | Training Only |

## Observation and Action Contract

### 34-Dimensional Proprioceptive Observation (`obs`)

`student_encoder_input` stacks **5 history slots** (`5 × 34 = 170`, oldest to newest). Because training appends the current observation twice per policy step (`duplicate_history_samples: true`), the 5 slots fed to `encoder.onnx` follow the exact temporal structure `[o_{t-2}, o_{t-2}, o_{t-1}, o_{t-1}, o_t]`. The Actor concatenates `[zt (12), obs (34)]` into a 46-dimensional vector.

| Slice | Dim | Quantity | Scale | Notes |
| --- | --- | --- | --- | --- |
| `0:3` | 3 | Base linear velocity placeholder | `0.0` | Fixed to zeros in both training actor obs and deployment |
| `3:6` | 3 | Base angular velocity (body frame) | `0.25` | IMU gyroscope `[wx, wy, wz]` |
| `6:9` | 3 | Projected gravity (body frame) | `1.0` | `R(quat)^(-1) * [0, 0, -1]` |
| `9:12` | 3 | Velocity command `[vx, vy, wz]` | `[2.0, 2.0, 0.25]` | Zeroed during standalone fall recovery |
| `12:15` | 3 | Left leg joint position delta | `1.0` | `q[0:3] - q_default[0:3]` (`abad_L`, `hip_L`, `knee_L`) |
| `15:18` | 3 | Right leg joint position delta | `1.0` | `q[4:7] - q_default[4:7]` (`abad_R`, `hip_R`, `knee_R`) |
| `18:26` | 8 | All joint velocities | `0.05` | All 8 joints including wheels |
| `26:34` | 8 | Previous applied action | `1.0` | Zero during the 31-step warm-up phase (indices `0..30`) |

Observations are clipped to `[-100.0, 100.0]`. Wheel angles (`q[3]`, `q[7]`) are intentionally excluded from joint-position observations because wheels rotate continuously.

### 8-Dimensional Action Contract (`action`)

Actions are clipped to `[-50.0, 50.0]` and mapped to hybrid low-level commands (`200 Hz` low-level loop, nominal `50 Hz` policy update):

| Index | Joint | Control Mode | Default Angle (rad) | Action Scale | Gains (`Kp` / `Kd`) | Torque Limit |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | `abad_L_Joint` | Position PD | `0.00` | `0.35` | `42.0` / `2.5` | `80.0 N·m` |
| 1 | `hip_L_Joint` | Position PD | `-0.35` | `0.50` | `42.0` / `2.5` | `80.0 N·m` |
| 2 | `knee_L_Joint` | Position PD | `0.75` | `0.50` | `42.0` / `2.5` | `80.0 N·m` |
| 3 | `wheel_L_Joint` | Velocity | `0.00` | `0.50` | `0.0` / `0.8` | `40.0 N·m` |
| 4 | `abad_R_Joint` | Position PD | `0.00` | `0.35` | `42.0` / `2.5` | `80.0 N·m` |
| 5 | `hip_R_Joint` | Position PD | `0.35` | `0.50` | `42.0` / `2.5` | `80.0 N·m` |
| 6 | `knee_R_Joint` | Position PD | `-0.75` | `0.50` | `42.0` / `2.5` | `80.0 N·m` |
| 7 | `wheel_R_Joint` | Velocity | `0.00` | `0.50` | `0.0` / `0.8` | `40.0 N·m` |

## Checksum Verification

Verify file integrity against `models/manifest.json` from the repository root:

```bash
sha256sum models/checkpoints/*.pt models/onnx/*.onnx
```

Expected SHA-256 digests:

- `models/checkpoints/policy.pt`: `d7ec7bacf46a76590e26b2b8bb3d4ecef65497f9414c6a4743f17b720cb22192`
- `models/checkpoints/student_encoder.pt`: `e9db54c72e57ea4d539845358c230b952fc4cc5bc0796cf6f0cc2231b7e05d49`
- `models/checkpoints/teacher_encoder.pt`: `dd999de2d9bbb18124fb707a0eda11b7889f6c89a1acebeb87bef9d74c3a4d11`
- `models/onnx/policy.onnx`: `9e38e1e930195a4be26e3ef047418070e4b7430eccb2bf0f016ae7b40db25dd4`
- `models/onnx/encoder.onnx`: `490bb0eefd4b4f097ce30351197a3fcf832081432a137315e148ca4bfe346ea9`

To replace the bundled weights with newly trained checkpoints, copy the new `.pt` files into `models/checkpoints/` and run `python export/export_onnx.py --sync-deploy` (with `onnxruntime` installed or `--verify-python`).

## Pretrained Model Weights License

All five bundled weight artifacts (`models/checkpoints/{policy,student_encoder,teacher_encoder}.pt`, `models/onnx/{policy,encoder}.onnx`, and their synchronized deployment copies under `deployment/controllers/model/WF_TRON1A/policy/getup_gym/{policy,encoder}.onnx`) were trained from scratch and exported independently by the repository author (`shanzhetong`) within this project's `WF_TRON1A` training environment. They consist solely of numerical neural-network weights with no third-party proprietary weights embedded, are copyrighted by `shanzhetong`, and are released under the repository's **BSD-3-Clause License** (see [`../LICENSE`](../LICENSE)) for public use, modification, and redistribution.
