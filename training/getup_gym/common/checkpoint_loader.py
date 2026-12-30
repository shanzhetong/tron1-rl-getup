"""Standalone checkpoint loader for evaluation without relying on logs/ layout."""

from pathlib import Path


def load_checkpoints_from_dir(runner, checkpoint_dir, load_optimizer=False):
    """Load policy.pt, student_encoder.pt, and optional teacher_encoder.pt from a directory."""
    ckpt_dir = Path(checkpoint_dir).resolve()
    if not ckpt_dir.is_dir():
        raise FileNotFoundError(f"Checkpoint directory does not exist: {ckpt_dir}")

    policy_path = ckpt_dir / "policy.pt"
    if not policy_path.is_file():
        raise FileNotFoundError(f"Missing required policy checkpoint: {policy_path}")
    runner.load(str(policy_path), load_optimizer=load_optimizer)

    loaded = {"policy": str(policy_path), "student_encoder": None, "teacher_encoder": None}

    if getattr(runner, "student_encoder", None) is not None:
        student_path = ckpt_dir / "student_encoder.pt"
        if not student_path.is_file():
            raise FileNotFoundError(
                f"Missing required student encoder checkpoint: {student_path}"
            )
        runner.encoder_load(
            str(student_path), encoder_type="student", load_optimizer=load_optimizer
        )
        loaded["student_encoder"] = str(student_path)

    if getattr(runner, "teacher_encoder", None) is not None:
        teacher_path = ckpt_dir / "teacher_encoder.pt"
        if teacher_path.is_file():
            runner.encoder_load(
                str(teacher_path), encoder_type="teacher", load_optimizer=load_optimizer
            )
            loaded["teacher_encoder"] = str(teacher_path)

    return loaded
