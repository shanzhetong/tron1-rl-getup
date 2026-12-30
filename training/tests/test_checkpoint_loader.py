"""Unit tests for standalone checkpoint directory loading (cold-clone evaluation without logs/)."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from getup_gym import GETUP_GYM_ROOT_DIR
from getup_gym.common.checkpoint_loader import load_checkpoints_from_dir
from getup_gym.modules.actor_critic import ActorCritic
from getup_gym.modules.encoder import StudentEncoder, TeacherEncoder
from getup_gym.runners.on_policy_runner import OnPolicyRunner


def test_load_checkpoints_from_models_dir_restores_all_weights():
    repo_root = Path(GETUP_GYM_ROOT_DIR).parent
    ckpt_dir = repo_root / "models" / "checkpoints"
    assert ckpt_dir.is_dir(), f"Expected bundled checkpoints at {ckpt_dir}"

    actor_critic = ActorCritic(
        num_actor_obs=46,
        num_critic_obs=234,
        num_actions=8,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
    )
    student_encoder = StudentEncoder(
        encoder_input_size=170,
        layer_size=12,
        encoder_hidden_dims=[256, 128],
        activation="elu",
    )
    teacher_encoder = TeacherEncoder(
        encoder_input_size=20,
        layer_size=12,
        encoder_hidden_dims=[256, 128],
        activation="elu",
    )

    runner = OnPolicyRunner.__new__(OnPolicyRunner)
    runner.device = "cpu"
    runner.num_steps_per_env = 24
    runner.current_learning_iteration = 0
    runner.env = SimpleNamespace(common_step_counter=0)
    runner.alg = SimpleNamespace(actor_critic=actor_critic, optimizer=None, learning_rate=5e-4)
    runner.student_encoder = student_encoder
    runner.teacher_encoder = teacher_encoder
    runner.student_encoder_alg = SimpleNamespace(student_optimizer=None)

    loaded = load_checkpoints_from_dir(runner, ckpt_dir, load_optimizer=False)
    assert loaded["policy"].endswith("policy.pt")
    assert loaded["student_encoder"].endswith("student_encoder.pt")
    assert loaded["teacher_encoder"].endswith("teacher_encoder.pt")
    assert runner.current_learning_iteration == 7500
    assert runner.env.common_step_counter == 7500 * 24

    # Verify loaded weights run inference cleanly with finite outputs
    with torch.no_grad():
        zt = student_encoder(torch.zeros(1, 170))["zt"]
        assert zt.shape == (1, 12)
        act = actor_critic.act_inference(torch.cat([zt, torch.zeros(1, 34)], dim=-1))
        assert act.shape == (1, 8)
        assert torch.all(torch.isfinite(act))


def test_load_checkpoints_from_dir_errors_when_required_files_missing(tmp_path):
    runner = OnPolicyRunner.__new__(OnPolicyRunner)
    with pytest.raises(FileNotFoundError, match="policy.pt"):
        load_checkpoints_from_dir(runner, tmp_path)
