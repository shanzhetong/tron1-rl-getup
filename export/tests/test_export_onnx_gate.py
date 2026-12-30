"""Unit tests for export/export_onnx.py atomic staging, permissions, NaN/Inf gating, and rollback."""

import builtins
import hashlib
import os
import shutil
import stat
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXPORT_SCRIPT = REPO_ROOT / "export" / "export_onnx.py"
if str(REPO_ROOT / "export") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "export"))

import export_onnx


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _mode(path: Path) -> int:
    return stat.S_IMODE(os.stat(path).st_mode)


def _seed_sentinels(out_dir: Path, deploy_dir: Path, mode: int = 0o644):
    out_dir.mkdir(parents=True, exist_ok=True)
    deploy_dir.mkdir(parents=True, exist_ok=True)
    sentinels = {
        out_dir / "policy.onnx": b"SENTINEL_OUT_POLICY",
        out_dir / "encoder.onnx": b"SENTINEL_OUT_ENCODER",
        deploy_dir / "policy.onnx": b"SENTINEL_DEPLOY_POLICY",
        deploy_dir / "encoder.onnx": b"SENTINEL_DEPLOY_ENCODER",
    }
    meta = {}
    for path, payload in sentinels.items():
        path.write_bytes(payload)
        os.chmod(path, mode)
        meta[path] = {
            "bytes": payload,
            "sha256": hashlib.sha256(payload).hexdigest(),
            "mode": mode,
        }
    return meta


def _assert_sentinels_unchanged(meta: dict):
    for path, info in meta.items():
        assert path.read_bytes() == info["bytes"], f"Target bytes changed: {path}"
        assert _sha256(path) == info["sha256"], f"Target SHA-256 changed: {path}"
        assert _mode(path) == info["mode"], f"Target mode changed: {oct(_mode(path))} != {oct(info['mode'])}"


def test_sync_deploy_refuses_skip_verify_without_touching_targets(tmp_path):
    out_dir = tmp_path / "out"
    deploy_dir = tmp_path / "deploy"
    meta = _seed_sentinels(out_dir, deploy_dir)

    proc = subprocess.run(
        [
            sys.executable,
            str(EXPORT_SCRIPT),
            "--output-dir",
            str(out_dir),
            "--deploy-dir",
            str(deploy_dir),
            "--sync-deploy",
            "--skip-verify",
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0
    assert "cannot be combined" in proc.stderr
    _assert_sentinels_unchanged(meta)


@pytest.mark.parametrize("bad_atol", ["-1e-5", "nan", "inf", "-inf"])
def test_invalid_atol_is_rejected_without_touching_targets(tmp_path, bad_atol):
    out_dir = tmp_path / "out"
    deploy_dir = tmp_path / "deploy"
    meta = _seed_sentinels(out_dir, deploy_dir)

    proc = subprocess.run(
        [
            sys.executable,
            str(EXPORT_SCRIPT),
            "--output-dir",
            str(out_dir),
            "--deploy-dir",
            str(deploy_dir),
            f"--atol={bad_atol}",
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0
    assert "finite non-negative" in proc.stderr
    _assert_sentinels_unchanged(meta)


def test_missing_onnxruntime_fails_closed_and_preserves_existing_files(tmp_path, monkeypatch):
    out_dir = tmp_path / "out"
    deploy_dir = tmp_path / "deploy"
    meta = _seed_sentinels(out_dir, deploy_dir)

    real_import = builtins.__import__

    def _block_ort(name, *args, **kwargs):
        if name == "onnxruntime":
            raise ImportError("simulated missing onnxruntime")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_ort)

    with pytest.raises(RuntimeError, match="onnxruntime is not installed"):
        export_onnx.main(
            [
                "--output-dir",
                str(out_dir),
                "--deploy-dir",
                str(deploy_dir),
                "--sync-deploy",
            ]
        )

    _assert_sentinels_unchanged(meta)


@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
def test_non_finite_ort_output_is_rejected_and_preserves_targets(tmp_path, monkeypatch, bad_value):
    out_dir = tmp_path / "out"
    deploy_dir = tmp_path / "deploy"
    meta = _seed_sentinels(out_dir, deploy_dir)

    class _FakeSession:
        def __init__(self, path, providers=None):
            self.name = Path(path).name

        def run(self, _outputs, feed):
            arr = next(iter(feed.values()))
            out_dim = 8 if "policy" in self.name else 12
            return [np.full((arr.shape[0], out_dim), bad_value, dtype=np.float32)]

    fake_ort = types.SimpleNamespace(InferenceSession=_FakeSession)
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)

    with pytest.raises(RuntimeError, match="non-finite"):
        export_onnx.main(
            [
                "--output-dir",
                str(out_dir),
                "--deploy-dir",
                str(deploy_dir),
                "--sync-deploy",
            ]
        )

    _assert_sentinels_unchanged(meta)


def test_verification_failure_aborts_before_replacing_targets(tmp_path, monkeypatch):
    out_dir = tmp_path / "out"
    deploy_dir = tmp_path / "deploy"
    meta = _seed_sentinels(out_dir, deploy_dir)

    def _fail_verify(*args, **kwargs):
        raise RuntimeError("ONNX numerical check failed: simulated mismatch > atol")

    monkeypatch.setattr(export_onnx, "verify_with_onnxruntime", _fail_verify)

    with pytest.raises(RuntimeError, match="simulated mismatch"):
        export_onnx.main(
            [
                "--output-dir",
                str(out_dir),
                "--deploy-dir",
                str(deploy_dir),
                "--sync-deploy",
            ]
        )

    _assert_sentinels_unchanged(meta)


def test_mid_group_replace_failure_rolls_back_bytes_and_permissions(tmp_path, monkeypatch):
    out_dir = tmp_path / "out"
    deploy_dir = tmp_path / "deploy"
    meta = _seed_sentinels(out_dir, deploy_dir, mode=0o644)

    src_dir = tmp_path / "src"
    src_dir.mkdir()
    src_policy = src_dir / "policy.onnx"
    src_encoder = src_dir / "encoder.onnx"
    src_policy.write_bytes(b"NEW_POLICY_PAYLOAD")
    src_encoder.write_bytes(b"NEW_ENCODER_PAYLOAD")

    pairs = [
        (src_policy, out_dir / "policy.onnx"),
        (src_encoder, out_dir / "encoder.onnx"),
        (src_policy, deploy_dir / "policy.onnx"),
        (src_encoder, deploy_dir / "encoder.onnx"),
    ]

    real_replace = os.replace
    commit_calls = {"n": 0}

    def _flaky_replace(src, dst):
        if str(src).endswith(".stage.tmp"):
            commit_calls["n"] += 1
            if commit_calls["n"] == 2:
                raise OSError("simulated disk error on second file replace")
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", _flaky_replace)

    with pytest.raises(OSError, match="simulated disk error"):
        export_onnx.atomic_replace_file_group(pairs)

    _assert_sentinels_unchanged(meta)
    assert list(out_dir.glob("*.tmp")) == []
    assert list(deploy_dir.glob("*.tmp")) == []


def test_dual_fault_preserves_unrecovered_backup_and_reports_diagnostics(tmp_path, monkeypatch):
    """Forward failure on 3rd replace + rollback failure on 2nd target must keep 2nd backup intact."""
    out_dir = tmp_path / "out"
    deploy_dir = tmp_path / "deploy"
    meta = _seed_sentinels(out_dir, deploy_dir, mode=0o644)

    src_dir = tmp_path / "src"
    src_dir.mkdir()
    src_policy = src_dir / "policy.onnx"
    src_encoder = src_dir / "encoder.onnx"
    src_policy.write_bytes(b"NEW_POLICY_V2")
    src_encoder.write_bytes(b"NEW_ENCODER_V2")

    target_1 = out_dir / "policy.onnx"
    target_2 = out_dir / "encoder.onnx"
    target_3 = deploy_dir / "policy.onnx"
    target_4 = deploy_dir / "encoder.onnx"
    pairs = [
        (src_policy, target_1),
        (src_encoder, target_2),
        (src_policy, target_3),
        (src_encoder, target_4),
    ]

    real_replace = os.replace
    forward_calls = {"n": 0}

    def _dual_fault_replace(src, dst):
        src_s = str(src)
        dst_s = str(dst)
        if src_s.endswith(".stage.tmp"):
            forward_calls["n"] += 1
            if forward_calls["n"] == 3:
                raise OSError("simulated forward failure on target_3")
        elif src_s.endswith(".bak.tmp") and dst_s == str(target_2):
            raise OSError("simulated rollback failure on target_2")
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", _dual_fault_replace)

    with pytest.raises(RuntimeError) as exc_info:
        export_onnx.atomic_replace_file_group(pairs)

    msg = str(exc_info.value)
    assert "simulated forward failure on target_3" in msg
    assert "simulated rollback failure on target_2" in msg
    assert str(target_2) in msg
    assert isinstance(exc_info.value.__cause__, OSError)

    # 1. Target 1 rolled back cleanly with exact SHA-256 & 0o644; its backup is removed.
    assert _sha256(target_1) == meta[target_1]["sha256"]
    assert _mode(target_1) == 0o644
    assert list(out_dir.glob(".policy.onnx.*.bak.tmp")) == []

    # 2. Targets 3 and 4 were never replaced and have no leftover temp/backup files.
    assert _sha256(target_3) == meta[target_3]["sha256"]
    assert _sha256(target_4) == meta[target_4]["sha256"]
    assert list(deploy_dir.glob("*.tmp")) == []

    # 3. Target 2's backup MUST remain on disk, be mentioned in the error message,
    #    and recover target_2 to exact original SHA-256 and 0o644 mode!
    remaining_baks = list(out_dir.glob(".encoder.onnx.*.bak.tmp"))
    assert len(remaining_baks) == 1
    preserved_bak = remaining_baks[0]
    assert str(preserved_bak) in msg
    assert _sha256(preserved_bak) == meta[target_2]["sha256"]
    assert _mode(preserved_bak) == 0o644

    # Verify manual recovery from preserved backup restores exact bytes & mode
    shutil.copy2(preserved_bak, target_2)
    assert _sha256(target_2) == meta[target_2]["sha256"]
    assert _mode(target_2) == 0o644


def test_normal_export_and_replace_preserves_0644_and_existing_mode(tmp_path):
    # Case 1: Newly created export targets get standard 0o644 (never 0o600)
    out_new = tmp_path / "out_new"
    export_onnx.main(["--output-dir", str(out_new), "--skip-verify"])
    assert (out_new / "policy.onnx").stat().st_size > 100_000
    assert (out_new / "encoder.onnx").stat().st_size > 100_000
    assert _mode(out_new / "policy.onnx") == 0o644
    assert _mode(out_new / "encoder.onnx") == 0o644

    # Case 2: Overwriting an existing file preserves its original permission mode (e.g. 0o640)
    dst_custom = tmp_path / "custom" / "policy.onnx"
    dst_custom.parent.mkdir()
    dst_custom.write_bytes(b"OLD")
    os.chmod(dst_custom, 0o640)
    export_onnx.atomic_replace_file_group([(out_new / "policy.onnx", dst_custom)])
    assert _mode(dst_custom) == 0o640
    assert _sha256(dst_custom) == _sha256(out_new / "policy.onnx")
