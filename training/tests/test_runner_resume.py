from types import SimpleNamespace

import torch

from getup_gym.runners.on_policy_runner import OnPolicyRunner


def test_load_restores_adaptive_learning_rate_and_iteration(tmp_path):
    source_model = torch.nn.Linear(2, 1)
    source_optimizer = torch.optim.Adam(source_model.parameters(), lr=1.0e-5)
    checkpoint = tmp_path / "checkpoint_resume.pt"
    torch.save(
        {
            "model_state_dict": source_model.state_dict(),
            "optimizer_state_dict": source_optimizer.state_dict(),
            "iter": 3850,
            "infos": None,
        },
        checkpoint,
    )

    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.Adam(model.parameters(), lr=5.0e-4)
    runner = OnPolicyRunner.__new__(OnPolicyRunner)
    runner.device = "cpu"
    runner.num_steps_per_env = 24
    runner.env = SimpleNamespace(common_step_counter=0)
    runner.alg = SimpleNamespace(
        actor_critic=model,
        optimizer=optimizer,
        learning_rate=5.0e-4,
    )

    runner.load(str(checkpoint))

    assert runner.alg.optimizer.param_groups[0]["lr"] == 1.0e-5
    assert runner.alg.learning_rate == 1.0e-5
    assert runner.current_learning_iteration == 3850
    assert runner.env.common_step_counter == 3850 * 24


def test_weights_only_load_keeps_fresh_optimizer_and_iteration(tmp_path):
    source_model = torch.nn.Linear(2, 1)
    source_optimizer = torch.optim.Adam(source_model.parameters(), lr=1.0e-5)
    checkpoint = tmp_path / "checkpoint_weights.pt"
    torch.save(
        {
            "model_state_dict": source_model.state_dict(),
            "optimizer_state_dict": source_optimizer.state_dict(),
            "iter": 7500,
            "infos": {"env_state": {"pose_curriculum_stage": 3}},
        },
        checkpoint,
    )

    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.Adam(model.parameters(), lr=5.0e-4)
    runner = OnPolicyRunner.__new__(OnPolicyRunner)
    runner.device = "cpu"
    runner.num_steps_per_env = 24
    runner.current_learning_iteration = 0
    runner.env = SimpleNamespace(common_step_counter=0)
    runner.alg = SimpleNamespace(
        actor_critic=model,
        optimizer=optimizer,
        learning_rate=5.0e-4,
    )

    runner.load(
        str(checkpoint),
        load_optimizer=False,
        restore_iteration=False,
        restore_env_state=False,
    )

    for source, loaded in zip(source_model.parameters(), model.parameters()):
        assert torch.equal(source, loaded)
    assert runner.alg.optimizer.param_groups[0]["lr"] == 5.0e-4
    assert runner.current_learning_iteration == 0
    assert runner.env.common_step_counter == 0
