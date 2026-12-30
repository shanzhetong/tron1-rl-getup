# Model Export Module (`export/`)

Standalone PyTorch-to-ONNX exporter with atomic staging and mandatory ONNX Runtime numerical consistency gating for TRON1 Actor and Student Encoder checkpoints.

## Features

- **No Isaac Gym Dependency**: Infers layer shapes directly from checkpoint `state_dict` tensors and automatically inserts `../training` into `sys.path`, allowing export on CPU-only or deployment machines.
- **Atomic Transactional Staging & Fail-Closed Protection**: Exports `policy.onnx` and `encoder.onnx` into a temporary staging directory first, verifies that both PyTorch reference outputs and ONNX Runtime outputs are finite (rejecting `NaN`/`Inf`) and within a finite non-negative `--atol`, and only then commits all target replacements (`models/onnx/` and optional `--sync-deploy` destination) via `atomic_replace_file_group()`. If any mid-group replacement fails with an I/O error, all previously replaced files are automatically rolled back to their exact original bytes.
- **Mandatory Verification Gate for `--sync-deploy`**: Passing `--sync-deploy` requires a passing `onnxruntime` numerical check (either in-process or via `--verify-python`) with finite `max_abs_error <= atol` on both zero and random inputs. Combining `--sync-deploy` with `--skip-verify`, passing invalid `--atol` (`< 0`, `NaN`, or `Inf`), missing `onnxruntime` without `--verify-python`, or encountering non-finite / out-of-tolerance outputs aborts with a non-zero exit code and leaves all target files unmodified.

## Usage

### Export and Verify (PyTorch + ONNX Runtime in Same Environment)

```bash
python export/export_onnx.py --sync-deploy
```

### Export from a PyTorch-Only Environment with Cross-Env Verification

```bash
python export/export_onnx.py \
  --sync-deploy \
  --verify-python /path/to/deploy_env/bin/python
```

### Export Custom Checkpoints from a Training Run

```bash
python export/export_onnx.py \
  --policy training/logs/Tron1WheelFoot/<run_name>/model_<iter>.pt \
  --student-encoder training/logs/Tron1WheelFoot/<run_name>/student_encoder_model/model_<iter>.pt \
  --output-dir models/onnx \
  --sync-deploy
```

### Run Export Gate Unit Tests

```bash
pytest export/tests
```

## CLI Options

| Flag | Default | Description |
| --- | --- | --- |
| `--policy` | `models/checkpoints/policy.pt` | Path to Actor-Critic PyTorch checkpoint |
| `--student-encoder` | `models/checkpoints/student_encoder.pt` | Path to Student Encoder PyTorch checkpoint |
| `--output-dir` | `models/onnx` | Destination directory for `policy.onnx` and `encoder.onnx` |
| `--sync-deploy` | `False` | Atomically copy verified ONNX files into `deployment/controllers/model/WF_TRON1A/policy/getup_gym/` |
| `--deploy-dir` | `deployment/controllers/model/WF_TRON1A/policy/getup_gym` | Custom deployment sync target directory |
| `--activation` | `elu` | MLP activation function (`elu`, `selu`, `relu`, `lrelu`, `tanh`, `sigmoid`) |
| `--opset` | `11` | Target ONNX opset version |
| `--atol` | `1e-5` | Maximum allowed absolute numerical error |
| `--verify-python` | `None` | Optional external Python executable with `onnxruntime` installed |
| `--skip-verify` | `False` | Skip ONNX Runtime verification for local debugging (strictly forbidden when `--sync-deploy` is set) |

## Exported Graph Contract

| File | Input Name & Shape | Output Name & Shape |
| --- | --- | --- |
| `encoder.onnx` | `student_encoder_input`: `[1, 170]` (`float32`) | `zt`: `[1, 12]` (`float32`) |
| `policy.onnx` | `observation`: `[1, 46]` (`float32`) | `action`: `[1, 8]` (`float32`) |
