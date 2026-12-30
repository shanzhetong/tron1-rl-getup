"""Export TRON1 actor and student encoder checkpoints to ONNX.

This script runs standalone without Isaac Gym. It automatically adds
``../training`` to ``sys.path``, restores network dimensions directly from
checkpoint tensors, exports ``policy.onnx`` and ``encoder.onnx`` into a
temporary staging directory, enforces finite ONNX Runtime numerical consistency
verification before transactionally replacing target files (with automatic
rollback on mid-group I/O failure), and optionally syncs verified weights into
the deployment directory.
"""

import argparse
import inspect
import json
import math
import os
import shutil
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
TRAINING_DIR = REPO_ROOT / "training"
DEFAULT_POLICY_CKPT = REPO_ROOT / "models" / "checkpoints" / "policy.pt"
DEFAULT_ENCODER_CKPT = REPO_ROOT / "models" / "checkpoints" / "student_encoder.pt"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "models" / "onnx"
DEFAULT_DEPLOY_DIR = (
    REPO_ROOT
    / "deployment"
    / "controllers"
    / "model"
    / "WF_TRON1A"
    / "policy"
    / "getup_gym"
)

if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

from getup_gym.modules.actor_critic import ActorCritic
from getup_gym.modules.encoder import StudentEncoder


class StudentEncoderTensor(nn.Module):
    """ONNX-friendly wrapper returning the latent tensor ``zt`` directly."""

    def __init__(self, encoder: StudentEncoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, student_encoder_input: torch.Tensor) -> torch.Tensor:
        return self.encoder(student_encoder_input)["zt"]


def validate_atol(atol: float) -> float:
    """Validate that numerical tolerance is a finite non-negative float."""
    val = float(atol)
    if not (math.isfinite(val) and val >= 0.0):
        raise ValueError(f"--atol must be a finite non-negative float, got {atol!r}")
    return val


def load_state_dict(path: Path) -> dict:
    load_kwargs = {"map_location": "cpu"}
    if "weights_only" in inspect.signature(torch.load).parameters:
        load_kwargs["weights_only"] = False
    checkpoint = torch.load(str(path), **load_kwargs)
    if "model_state_dict" not in checkpoint:
        raise KeyError(f"{path} does not contain 'model_state_dict'")
    return checkpoint["model_state_dict"]


def linear_out_features(state_dict: dict, prefix: str) -> list:
    ids = sorted(
        int(key.split(".")[1])
        for key in state_dict
        if key.startswith(f"{prefix}.") and key.endswith(".weight")
    )
    return [state_dict[f"{prefix}.{idx}.weight"].shape[0] for idx in ids]


def build_actor_critic(state_dict: dict, activation: str) -> ActorCritic:
    actor_dims = linear_out_features(state_dict, "actor")
    critic_dims = linear_out_features(state_dict, "critic")
    if len(actor_dims) < 2 or len(critic_dims) < 2:
        raise ValueError("Unexpected actor/critic checkpoint layout")

    actor_input_dim = state_dict["actor.0.weight"].shape[1]
    critic_input_dim = state_dict["critic.0.weight"].shape[1]
    num_actions = actor_dims[-1]
    init_noise_std = float(state_dict.get("std", torch.ones(1)).mean().item())

    model = ActorCritic(
        num_actor_obs=actor_input_dim,
        num_critic_obs=critic_input_dim,
        num_actions=num_actions,
        actor_hidden_dims=actor_dims[:-1],
        critic_hidden_dims=critic_dims[:-1],
        activation=activation,
        init_noise_std=init_noise_std,
    )
    model.load_state_dict(state_dict)
    model.eval()
    return model


def build_student_encoder(state_dict: dict, activation: str) -> StudentEncoder:
    encoder_dims = linear_out_features(state_dict, "encoder")
    if len(encoder_dims) < 2:
        raise ValueError("Unexpected student encoder checkpoint layout")

    encoder_input_dim = state_dict["encoder.0.weight"].shape[1]
    layer_size = encoder_dims[-1]
    model = StudentEncoder(
        encoder_input_size=encoder_input_dim,
        layer_size=layer_size,
        encoder_hidden_dims=encoder_dims[:-1],
        activation=activation,
    )
    model.load_state_dict(state_dict)
    model.eval()
    return model


def export_onnx(
    model: nn.Module,
    example: torch.Tensor,
    path: Path,
    input_name: str,
    output_name: str,
    opset: int,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    export_kwargs = {
        "input_names": [input_name],
        "output_names": [output_name],
        "opset_version": opset,
        "do_constant_folding": True,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False
    torch.onnx.export(model, example, str(path), **export_kwargs)


def atomic_replace_file_group(pairs) -> None:
    """Transactionally replace all ``(src, dst)`` files preserving permissions and backups on dual-fault.

    - Preserves each existing destination's permission mode, or uses ``0o644`` for newly created files.
    - On forward failure, rolls back every previously replaced target independently.
    - If a rollback step itself fails (dual fault), preserves that unrecovered target's backup file
      on disk and raises a diagnostic RuntimeError containing the forward error, rollback error(s),
      unrecovered target path(s), and preserved backup path(s).
    """
    normalized = [(Path(src), Path(dst)) for src, dst in pairs]
    entries = []
    commit_succeeded = False
    try:
        # Step 1: Stage each artifact inside its destination directory with target permissions
        # and back up pre-existing destinations before performing any os.replace.
        for src, dst in normalized:
            dst.parent.mkdir(parents=True, exist_ok=True)
            existed = dst.exists()
            target_mode = stat.S_IMODE(os.stat(dst).st_mode) if existed else 0o644

            fd, tmp_name = tempfile.mkstemp(
                prefix=f".{dst.name}.", suffix=".stage.tmp", dir=str(dst.parent)
            )
            tmp_path = Path(tmp_name)
            try:
                with os.fdopen(fd, "wb") as out_f, open(src, "rb") as in_f:
                    shutil.copyfileobj(in_f, out_f)
                    out_f.flush()
                    os.fsync(out_f.fileno())
                os.chmod(str(tmp_path), target_mode)
            except Exception:
                if tmp_path.exists():
                    tmp_path.unlink()
                raise

            bak_path = None
            if existed:
                bfd, btmp = tempfile.mkstemp(
                    prefix=f".{dst.name}.", suffix=".bak.tmp", dir=str(dst.parent)
                )
                bak_path = Path(btmp)
                try:
                    with os.fdopen(bfd, "wb") as out_f, open(dst, "rb") as in_f:
                        shutil.copyfileobj(in_f, out_f)
                        out_f.flush()
                        os.fsync(out_f.fileno())
                    os.chmod(str(bak_path), target_mode)
                except Exception:
                    if bak_path.exists():
                        bak_path.unlink()
                    if tmp_path.exists():
                        tmp_path.unlink()
                    raise

            entries.append(
                {
                    "tmp_path": tmp_path,
                    "dst": dst,
                    "bak_path": bak_path,
                    "orig_mode": target_mode if existed else None,
                    "replaced": False,
                    "keep_backup": False,
                }
            )

        # Step 2: Commit replacements atomically; on error, roll back prior entries independently.
        for entry in entries:
            os.replace(str(entry["tmp_path"]), str(entry["dst"]))
            entry["replaced"] = True

        commit_succeeded = True
    except Exception as forward_exc:
        rollback_failures = []
        for entry in reversed(entries):
            if not entry["replaced"]:
                continue
            dst = entry["dst"]
            bak_path = entry["bak_path"]
            orig_mode = entry["orig_mode"]
            try:
                if bak_path is not None:
                    os.replace(str(bak_path), str(dst))
                    if orig_mode is not None:
                        os.chmod(str(dst), orig_mode)
                elif dst.exists():
                    dst.unlink()
                entry["keep_backup"] = False
            except Exception as rb_exc:
                # Preserve the backup file on disk so operator can recover losslessly.
                if bak_path is not None:
                    entry["keep_backup"] = True
                rollback_failures.append(
                    {
                        "target": str(dst),
                        "backup": str(bak_path) if bak_path is not None else None,
                        "error": f"{type(rb_exc).__name__}: {rb_exc}",
                    }
                )

        if rollback_failures:
            unrecovered = [item["target"] for item in rollback_failures]
            preserved_backups = [item["backup"] for item in rollback_failures if item["backup"]]
            rb_details = "; ".join(
                f"{item['target']} (backup={item['backup']}): {item['error']}"
                for item in rollback_failures
            )
            raise RuntimeError(
                "Transactional file replacement failed and rollback encountered secondary error(s). "
                f"forward_error={type(forward_exc).__name__}: {forward_exc}; "
                f"rollback_errors=[{rb_details}]; "
                f"unrecovered_targets={unrecovered}; "
                f"preserved_backups={preserved_backups}"
            ) from forward_exc
        raise
    finally:
        for entry in entries:
            tmp_path = entry["tmp_path"]
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except Exception:
                    pass
            bak_path = entry["bak_path"]
            # Only remove backup when commit succeeded OR this entry does not need backup preservation.
            if bak_path is not None and (commit_succeeded or not entry["keep_backup"]):
                if bak_path.exists():
                    try:
                        bak_path.unlink()
                    except Exception:
                        pass


def _assert_finite_within_atol(
    onnx_name: str,
    tag: str,
    expected: np.ndarray,
    actual: np.ndarray,
    atol: float,
) -> float:
    atol = validate_atol(atol)
    if not np.all(np.isfinite(expected)):
        raise RuntimeError(
            f"PyTorch reference output contains non-finite values (NaN/Inf) for {onnx_name} [{tag}]"
        )
    if not np.all(np.isfinite(actual)):
        raise RuntimeError(
            f"ONNX Runtime output contains non-finite values (NaN/Inf) for {onnx_name} [{tag}]"
        )
    max_abs_error = float(np.max(np.abs(actual - expected)))
    if not (math.isfinite(max_abs_error) and max_abs_error <= atol):
        raise RuntimeError(
            f"ONNX numerical check failed for {onnx_name} [{tag}]: "
            f"max_abs_error={max_abs_error:.6g} exceeds atol={atol:.6g}"
        )
    return max_abs_error


def _check_with_local_ort(
    onnx_path: Path,
    input_name: str,
    samples: dict,
    atol: float,
) -> bool:
    try:
        import onnxruntime as ort
    except ImportError:
        return False

    atol = validate_atol(atol)
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    for tag, (inp, expected) in samples.items():
        actual = session.run(None, {input_name: inp})[0]
        max_abs_error = _assert_finite_within_atol(onnx_path.name, tag, expected, actual, atol)
        print(f"{onnx_path.name} [{tag}]: max_abs_error={max_abs_error:.6g}")
    return True


def _check_with_external_python(
    python_exe: str,
    onnx_path: Path,
    input_name: str,
    samples: dict,
    atol: float,
) -> None:
    atol = validate_atol(atol)
    with tempfile.TemporaryDirectory() as tmpdir:
        npz_path = Path(tmpdir) / "samples.npz"
        arrays = {}
        tags = list(samples.keys())
        for tag, (inp, expected) in samples.items():
            if not np.all(np.isfinite(expected)):
                raise RuntimeError(
                    f"PyTorch reference output contains non-finite values for {onnx_path.name} [{tag}]"
                )
            arrays[f"{tag}_in"] = inp
            arrays[f"{tag}_exp"] = expected
        np.savez(npz_path, **arrays)
        helper = "\n".join(
            [
                "import json, math, sys, numpy as np, onnxruntime as ort",
                "onnx_path, input_name, npz_path, tags_json, atol_str = sys.argv[1:6]",
                "atol = float(atol_str)",
                "if not (math.isfinite(atol) and atol >= 0.0):",
                "    print(json.dumps({'error': f'invalid atol: {atol!r}'}))",
                "    sys.exit(4)",
                "tags = json.loads(tags_json)",
                "data = np.load(npz_path)",
                "sess = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])",
                "errs = {}",
                "for t in tags:",
                "    exp = data[t + '_exp']",
                "    out = sess.run(None, {input_name: data[t + '_in']})[0]",
                "    if not (np.all(np.isfinite(exp)) and np.all(np.isfinite(out))):",
                "        print(json.dumps({'error': f'non-finite output (NaN/Inf) for {t}'}))",
                "        sys.exit(3)",
                "    diff = float(np.max(np.abs(out - exp)))",
                "    if not (math.isfinite(diff) and diff <= atol):",
                "        print(json.dumps({'error': f'{t}: max_abs_error={diff:.6g} exceeds atol={atol:.6g}'}))",
                "        sys.exit(2)",
                "    errs[t] = diff",
                "print(json.dumps(errs))",
                "sys.exit(0)",
            ]
        )
        proc = subprocess.run(
            [
                python_exe,
                "-c",
                helper,
                str(onnx_path),
                input_name,
                str(npz_path),
                json.dumps(tags),
                str(atol),
            ],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"External ONNX Runtime verification failed for {onnx_path.name}: "
                f"stdout={proc.stdout.strip()} stderr={proc.stderr.strip()}"
            )
        errs = json.loads(proc.stdout.strip().splitlines()[-1])
        for tag, err in errs.items():
            if not (isinstance(err, (int, float)) and math.isfinite(err) and err <= atol):
                raise RuntimeError(
                    f"External ONNX Runtime returned invalid error {err!r} for {onnx_path.name} [{tag}]"
                )
            print(f"{onnx_path.name} [{tag}] (via {python_exe}): max_abs_error={err:.6g}")


def verify_with_onnxruntime(
    onnx_path: Path,
    input_name: str,
    samples: dict,
    atol: float,
    verify_python: str = None,
) -> None:
    atol = validate_atol(atol)
    if verify_python:
        _check_with_external_python(verify_python, onnx_path, input_name, samples, atol)
        return
    if not _check_with_local_ort(onnx_path, input_name, samples, atol):
        raise RuntimeError(
            f"onnxruntime is not installed in {sys.executable}; cannot verify {onnx_path.name}. "
            "Install onnxruntime, pass --verify-python <python_with_onnxruntime>, "
            "or (without --sync-deploy) explicitly pass --skip-verify."
        )


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export TRON1 getup_gym checkpoints to ONNX with mandatory consistency gating."
    )
    parser.add_argument(
        "--policy",
        type=Path,
        default=DEFAULT_POLICY_CKPT,
        help=f"Path to policy checkpoint (default: {DEFAULT_POLICY_CKPT})",
    )
    parser.add_argument(
        "--student-encoder",
        type=Path,
        default=DEFAULT_ENCODER_CKPT,
        help=f"Path to student encoder checkpoint (default: {DEFAULT_ENCODER_CKPT})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Output directory for policy.onnx and encoder.onnx (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--sync-deploy",
        action="store_true",
        help=f"Transactionally sync verified ONNX models to {DEFAULT_DEPLOY_DIR}",
    )
    parser.add_argument(
        "--deploy-dir",
        type=Path,
        default=DEFAULT_DEPLOY_DIR,
        help="Target directory when --sync-deploy is enabled",
    )
    parser.add_argument(
        "--activation",
        default="elu",
        choices=["elu", "selu", "relu", "lrelu", "tanh", "sigmoid"],
        help="MLP activation function (default: elu)",
    )
    parser.add_argument(
        "--opset",
        type=int,
        default=11,
        help="ONNX opset version (default: 11)",
    )
    parser.add_argument(
        "--atol",
        type=float,
        default=1e-5,
        help="Maximum allowed absolute error against PyTorch (finite, >= 0, default: 1e-5)",
    )
    parser.add_argument(
        "--verify-python",
        type=str,
        default=None,
        help="Optional Python interpreter with onnxruntime installed for cross-env verification",
    )
    parser.add_argument(
        "--skip-verify",
        action="store_true",
        help="Skip ONNX Runtime verification (forbidden when --sync-deploy is set)",
    )
    args = parser.parse_args(argv)
    if args.sync_deploy and args.skip_verify:
        parser.error("--sync-deploy cannot be combined with --skip-verify")
    try:
        args.atol = validate_atol(args.atol)
    except ValueError as exc:
        parser.error(str(exc))
    return args


def main(argv=None) -> None:
    args = parse_args(argv)
    atol = validate_atol(args.atol)
    output_dir = args.output_dir.resolve()
    deploy_dir = args.deploy_dir.resolve()

    policy_state = load_state_dict(args.policy.resolve())
    encoder_state = load_state_dict(args.student_encoder.resolve())
    actor_critic = build_actor_critic(policy_state, args.activation)
    student_encoder = build_student_encoder(encoder_state, args.activation)

    policy = actor_critic.actor.cpu().eval()
    encoder = StudentEncoderTensor(student_encoder.cpu().eval())

    torch.manual_seed(0)
    obs_zero = torch.zeros(1, actor_critic.mlp_input_dim_a, dtype=torch.float32)
    obs_rand = torch.randn(1, actor_critic.mlp_input_dim_a, dtype=torch.float32)
    enc_zero = torch.zeros(1, student_encoder.encoder_input_size, dtype=torch.float32)
    enc_rand = torch.randn(1, student_encoder.encoder_input_size, dtype=torch.float32)

    with torch.no_grad():
        policy_samples = {
            "zeros": (obs_zero.numpy(), policy(obs_zero).numpy()),
            "random": (obs_rand.numpy(), policy(obs_rand).numpy()),
        }
        encoder_samples = {
            "zeros": (enc_zero.numpy(), encoder(enc_zero).numpy()),
            "random": (enc_rand.numpy(), encoder(enc_rand).numpy()),
        }

    with tempfile.TemporaryDirectory(prefix="tron1_onnx_stage_") as stage_dir:
        stage_root = Path(stage_dir)
        staged_policy = stage_root / "policy.onnx"
        staged_encoder = stage_root / "encoder.onnx"

        export_onnx(policy, obs_zero, staged_policy, "observation", "action", args.opset)
        export_onnx(encoder, enc_zero, staged_encoder, "student_encoder_input", "zt", args.opset)

        print(
            "shapes: "
            f"student_encoder_input={tuple(enc_zero.shape)}, "
            f"zt={tuple(encoder_samples['zeros'][1].shape)}, "
            f"observation={tuple(obs_zero.shape)}, "
            f"action={tuple(policy_samples['zeros'][1].shape)}"
        )

        if not args.skip_verify:
            verify_with_onnxruntime(
                staged_policy, "observation", policy_samples, atol, args.verify_python
            )
            verify_with_onnxruntime(
                staged_encoder, "student_encoder_input", encoder_samples, atol, args.verify_python
            )
        else:
            print("WARNING: ONNX Runtime numerical verification skipped (--skip-verify).")

        policy_path = output_dir / "policy.onnx"
        encoder_path = output_dir / "encoder.onnx"
        install_pairs = [
            (staged_policy, policy_path),
            (staged_encoder, encoder_path),
        ]
        if args.sync_deploy:
            install_pairs.extend(
                [
                    (staged_policy, deploy_dir / "policy.onnx"),
                    (staged_encoder, deploy_dir / "encoder.onnx"),
                ]
            )

        atomic_replace_file_group(install_pairs)
        print(f"exported {policy_path}")
        print(f"exported {encoder_path}")
        if args.sync_deploy:
            print(f"synced verified ONNX models to {deploy_dir}")


if __name__ == "__main__":
    main()
