import pytest

from getup_gym.reset_curriculum import linear_curriculum_fraction


def test_second_leg_pose_fraction_is_delayed_and_linearly_ramped():
    values = [
        linear_curriculum_fraction(i, 2000, 4000, 0.05, 0.25)
        for i in (0, 1999, 2000, 3000, 4000, 6000)
    ]
    assert values == pytest.approx([0.0, 0.0, 0.05, 0.15, 0.25, 0.25])


def test_second_leg_pose_fraction_supports_an_immediate_transition():
    assert linear_curriculum_fraction(2999, 3000, 3000, 0.05, 0.25) == 0.0
    assert linear_curriculum_fraction(3000, 3000, 3000, 0.05, 0.25) == 0.25
